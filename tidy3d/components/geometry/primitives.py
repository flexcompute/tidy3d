"""Concrete primitive geometrical objects."""

from __future__ import annotations

from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import shapely
from flexcompute.geometry.mesh import (
    icosphere_subdivisions,
    icosphere_triangles,
)
from flexcompute.geometry.primitives import N_SHAPELY_QUAD_SEGS_VISUALIZATION, unit_circle
from pydantic import Field

from tidy3d._optional_imports import verify_packages_import
from tidy3d.components.autograd import TracedSize1D, get_static
from tidy3d.components.autograd.path_utils import indexed_traced_paths, traced_paths
from tidy3d.components.autograd.types import PathType
from tidy3d.components.base import cached_property
from tidy3d.components.geometry import base
from tidy3d.components.geometry.base.core import _TRANSLATION_PATH
from tidy3d.components.geometry.mesh import TriangleMesh
from tidy3d.components.geometry.polyslab import PolySlab
from tidy3d.constants import MICROMETER, fp_eps
from tidy3d.exceptions import AdjointError, ValidationError
from tidy3d.log import log

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tidy3d.components.autograd import AutogradFieldMap
    from tidy3d.components.autograd.derivative_terms import ShapeDerivativeContext
    from tidy3d.components.autograd.types import GeometryAdjointSettings
    from tidy3d.components.types import Axis, Bound
    from tidy3d.em.translate.sample_sets import SamplingContext, SurfaceSampleSet

# canonical adjoint sample-set key for the sphere surface vertex samples
_SPHERE_SURFACE_KEY = ("surface_vertices",)

# Default number of points to discretize polyslab in `Cylinder.to_polyslab()`
_N_PTS_CYLINDER_POLYSLAB = 51
_MAX_ICOSPHERE_SUBDIVISIONS = 7  # this would have 164K vertices and 328K faces
_DEFAULT_EDGE_FRACTION = 0.25


def _zero_vjps(paths: list[PathType]) -> AutogradFieldMap:
    """Return scalar parameter zeros and a three-component rigid-translation zero."""
    return {path: (0.0, 0.0, 0.0) if path == _TRANSLATION_PATH else 0.0 for path in paths}


class _CollapsedAxisCylinder(NamedTuple):
    """Equivalent-cylinder setup for a sphere's collapsed-axis (planar) case.

    Produced by ``Sphere._collapsed_axis_cylinder`` and shared by sample-set
    generation and consumption so both build the identical cylinder.
    """

    cylinder: Cylinder
    """Equivalent cylinder through the sphere's cross section at the plane."""

    cyl_paths: set[tuple]
    """Cylinder derivative paths implied by the requested sphere paths."""

    delta: float
    """Signed offset of the plane from the sphere center along the collapsed axis."""

    radius_plane: float
    """Radius of the sphere's cross section in the plane."""

    bounds: Bound
    """Bounds of the equivalent cylinder's cross section."""

    bounds_intersect: Bound
    """Intersection of ``bounds`` with the simulation domain."""


class Sphere(base.Centered, base.Circular):
    """Spherical geometry.

    Example
    -------
    >>> b = Sphere(center=(1,2,3), radius=2)
    """

    _traced_supported_paths: ClassVar[tuple[PathType, ...]] = traced_paths(
        "radius",
        *indexed_traced_paths("center", 3),
    )

    radius: TracedSize1D = Field(
        title="Radius",
        description="Radius of geometry.",
        json_schema_extra={"units": MICROMETER},
    )

    @verify_packages_import(["trimesh"])
    def to_triangle_mesh(
        self,
        *,
        max_edge_length: float | None = None,
        subdivisions: int | None = None,
    ) -> TriangleMesh:
        """Approximate the sphere surface with a ``TriangleMesh``.

        Parameters
        ----------
        max_edge_length : float = None
            Maximum edge length for triangulation in micrometers.
        subdivisions : int = None
            Number of subdivisions for icosphere generation.

        Returns
        -------
        TriangleMesh
            Triangle mesh approximation of the sphere surface.
        """

        triangles = self._triangulated_surface(
            max_edge_length=max_edge_length, subdivisions=subdivisions
        )
        return TriangleMesh.from_triangles(triangles)

    @classmethod
    def unit_sphere_triangles(
        cls,
        *,
        target_edge_length: float | None = None,
        subdivisions: int | None = None,
    ) -> np.ndarray:
        """Return unit sphere triangles discretized via an icosphere."""

        unit_tris = UNIT_SPHERE._unit_sphere_triangles(
            target_edge_length=target_edge_length,
            subdivisions=subdivisions,
        )
        return unit_tris

    @staticmethod
    def _collapsed_axis_from_simulation_bounds(
        simulation_bounds: Bound,
        tol: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Indices of collapsed simulation axes and the simulation min bounds."""
        sim_min, sim_max = (np.asarray(arr, dtype=float) for arr in simulation_bounds)
        collapsed_indices = np.flatnonzero(np.isclose(sim_max - sim_min, 0.0, atol=tol))
        return collapsed_indices, sim_min

    def _make_adjoint_sample_sets(
        self, paths: list[PathType], ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> dict[PathType, SurfaceSampleSet]:
        """Generate surface vertex samples under the canonical ``("surface_vertices",)`` key.

        One triangulated-surface set serves the ``radius`` and all ``center`` paths;
        an explicit empty set means zero gradients (zero radius, fully clipped
        surface, or a doubly-collapsed simulation). For a singly-collapsed (planar)
        simulation, generation delegates to the equivalent ``Cylinder`` cross
        section, whose canonical keys are used instead.
        """
        from tidy3d.em.translate.sample_sets import SurfaceSampleSet

        radius = float(get_static(self.radius))
        if radius == 0.0:
            log.warning(
                "Sphere gradients cannot be computed for zero radius; gradients are zero.",
                log_once=True,
            )
            return {_SPHERE_SURFACE_KEY: SurfaceSampleSet.empty()}

        if ctx.material_wavelength is None:
            raise AdjointError(
                "'Sphere' adjoint sample-set generation requires 'material_wavelength' on "
                "the sampling context."
            )

        collapsed_indices, sim_min_collapsed = self._collapsed_axis_from_simulation_bounds(
            ctx.simulation_bounds, tol=settings.edge_clip_tolerance
        )
        if collapsed_indices.size:
            if collapsed_indices.size > 1:
                return {_SPHERE_SURFACE_KEY: SurfaceSampleSet.empty()}
            axis_idx = int(collapsed_indices[0])
            plane_value = float(sim_min_collapsed[axis_idx])
            collapsed_setup = self._collapsed_axis_cylinder(
                paths=paths,
                axis_idx=axis_idx,
                plane_value=plane_value,
                material_wavelength=ctx.material_wavelength,
                simulation_bounds=ctx.simulation_bounds,
                tol=settings.edge_clip_tolerance,
            )
            if collapsed_setup is None:
                return {_SPHERE_SURFACE_KEY: SurfaceSampleSet.empty()}
            ctx_cyl = ctx.updated_copy(
                bounds=collapsed_setup.bounds, bounds_intersect=collapsed_setup.bounds_intersect
            )
            return collapsed_setup.cylinder._make_adjoint_sample_sets(
                paths=sorted(collapsed_setup.cyl_paths, key=str), ctx=ctx_cyl, settings=settings
            )

        wvl_mat = ctx.material_wavelength
        target_edge = max(wvl_mat / settings.points_per_wavelength, np.finfo(float).eps)
        triangles = self._triangulated_surface(max_edge_length=target_edge)
        triangles = triangles.astype(settings.gradient_dtype_float, copy=False)

        sim_min, sim_max = (
            np.asarray(arr, dtype=settings.gradient_dtype_float) for arr in ctx.simulation_bounds
        )
        tol = settings.edge_clip_tolerance

        trimesh_obj = TriangleMesh._triangles_to_trimesh(triangles)
        vertices = np.asarray(trimesh_obj.vertices, dtype=settings.gradient_dtype_float)
        center = np.asarray(self.center, dtype=settings.gradient_dtype_float)
        verts_centered = vertices - center
        norms = np.linalg.norm(verts_centered, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normals = verts_centered / norms

        if vertices.size == 0:
            return {_SPHERE_SURFACE_KEY: SurfaceSampleSet.empty()}

        # get vertex weights
        faces = np.asarray(trimesh_obj.faces, dtype=int)
        face_areas = np.asarray(trimesh_obj.area_faces, dtype=settings.gradient_dtype_float)
        weights = np.zeros(len(vertices), dtype=settings.gradient_dtype_float)
        np.add.at(weights, faces[:, 0], face_areas / 3.0)
        np.add.at(weights, faces[:, 1], face_areas / 3.0)
        np.add.at(weights, faces[:, 2], face_areas / 3.0)

        perp1, perp2 = self._tangent_basis_from_normals(normals)

        valid_axes = np.abs(sim_max - sim_min) > tol
        inside_mask = np.all(
            vertices[:, valid_axes] >= (sim_min - tol)[valid_axes], axis=1
        ) & np.all(vertices[:, valid_axes] <= (sim_max + tol)[valid_axes], axis=1)

        if not np.any(inside_mask):
            return {_SPHERE_SURFACE_KEY: SurfaceSampleSet.empty()}

        sample_set = SurfaceSampleSet.from_arrays(
            points=vertices[inside_mask],
            normals=normals[inside_mask],
            perps1=perp1[inside_mask],
            perps2=perp2[inside_mask],
            weights=weights[inside_mask],
            pec_flat_perp_dims=(False, False),
        )
        return {_SPHERE_SURFACE_KEY: sample_set}

    def _compute_derivatives_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
    ) -> AutogradFieldMap:
        """Compute radius/center derivatives from pre-generated surface samples."""
        if not paths:
            return {}

        collapsed_indices, sim_min_collapsed = self._collapsed_axis_from_simulation_bounds(
            derivative_info.simulation_bounds, tol=derivative_info.settings.edge_clip_tolerance
        )
        if collapsed_indices.size:
            if collapsed_indices.size > 1:
                return _zero_vjps(paths)
            axis_idx = int(collapsed_indices[0])
            plane_value = float(sim_min_collapsed[axis_idx])
            return self._collapsed_axis_vjps_from_sample_sets(
                sample_sets=sample_sets,
                paths=paths,
                derivative_info=derivative_info,
                axis_idx=axis_idx,
                plane_value=plane_value,
            )

        if _SPHERE_SURFACE_KEY not in sample_sets:
            raise AdjointError(
                f"'Sphere' sample sets are missing the canonical {_SPHERE_SURFACE_KEY} key; "
                f"got keys {tuple(sample_sets)}."
            )
        sample_set = sample_sets[_SPHERE_SURFACE_KEY]
        if sample_set.num_points == 0:
            return _zero_vjps(paths)

        # velocities: center_i -> e_i everywhere (rigid); radius -> the outward normal, a
        # dilation whose collar extension keeps growing like |x|/R
        forces = self._sample_set_forces(derivative_info, _SPHERE_SURFACE_KEY)
        forces_dilation = self._sample_set_forces(
            derivative_info,
            _SPHERE_SURFACE_KEY,
            expansion_rate=1.0 / float(get_static(self.radius)),
        )
        normals_sel = sample_set.normals.values
        grad_center = np.sum(forces, axis=0)
        grad_radius = np.sum(np.einsum("ij,ij->i", forces_dilation, normals_sel))

        vjps: AutogradFieldMap = {}
        if _TRANSLATION_PATH in paths:
            vjps[_TRANSLATION_PATH] = tuple(grad_center.tolist())

        for path in paths:
            if path == _TRANSLATION_PATH:
                continue
            if path == ("radius",):
                vjps[path] = float(grad_radius)
            else:
                _, idx = path
                vjps[path] = float(grad_center[idx])

        return vjps

    def _collapsed_axis_cylinder(
        self,
        paths: list[PathType],
        axis_idx: int,
        plane_value: float,
        material_wavelength: float,
        simulation_bounds: Bound,
        tol: float,
    ) -> _CollapsedAxisCylinder | None:
        """Equivalent-cylinder setup for the collapsed-axis (planar) case.

        Returns ``None`` when the plane misses the sphere, no requested path maps to
        the cylinder, or the cylinder's cross section leaves the simulation domain —
        all of which yield zero gradients.
        """
        radius = float(self.radius)
        center = np.asarray(self.center, dtype=float)
        delta = plane_value - center[axis_idx]
        radius_sq = radius**2 - delta**2
        if radius_sq <= tol**2:
            return None

        radius_plane = float(np.sqrt(max(radius_sq, 0.0)))
        if radius_plane <= tol:
            return None

        cyl_paths: set[tuple[str, int | None]] = set()
        for path in paths:
            if path == ("radius",):
                cyl_paths.add(("radius",))
            elif path == _TRANSLATION_PATH or path[0] == "center":
                cyl_paths.update({_TRANSLATION_PATH, ("radius",)})

        if not cyl_paths:
            return None

        cyl_center = center.copy()
        cyl_center[axis_idx] = plane_value
        cylinder = Cylinder(
            center=tuple(cyl_center),
            radius=radius_plane,
            length=material_wavelength * 2.0,
            axis=axis_idx,
        )

        bounds_min = list(cyl_center)
        bounds_max = list(cyl_center)
        for dim in range(3):
            if dim == axis_idx:
                continue
            bounds_min[dim] = center[dim] - radius_plane
            bounds_max[dim] = center[dim] + radius_plane

        bounds = (tuple(bounds_min), tuple(bounds_max))
        sim_min_arr, sim_max_arr = (np.asarray(arr, dtype=float) for arr in simulation_bounds)
        intersect_min = tuple(max(bounds[0][i], sim_min_arr[i]) for i in range(3))
        intersect_max = tuple(min(bounds[1][i], sim_max_arr[i]) for i in range(3))
        if any(lo > hi for lo, hi in zip(intersect_min, intersect_max)):
            return None

        return _CollapsedAxisCylinder(
            cylinder=cylinder,
            cyl_paths=cyl_paths,
            delta=delta,
            radius_plane=radius_plane,
            bounds=bounds,
            bounds_intersect=(intersect_min, intersect_max),
        )

    def _collapsed_axis_vjps_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
        axis_idx: int,
        plane_value: float,
    ) -> AutogradFieldMap:
        """Consume collapsed-axis sample sets through the equivalent cylinder."""
        collapsed_setup = self._collapsed_axis_cylinder(
            paths=paths,
            axis_idx=axis_idx,
            plane_value=plane_value,
            material_wavelength=derivative_info.resolved_material_wavelength,
            simulation_bounds=derivative_info.simulation_bounds,
            tol=derivative_info.settings.edge_clip_tolerance,
        )
        if collapsed_setup is None:
            return _zero_vjps(paths)

        cyl_paths_sorted = sorted(collapsed_setup.cyl_paths, key=str)
        vjps_cyl = collapsed_setup.cylinder._compute_derivatives_from_sample_sets(
            sample_sets=sample_sets,
            paths=cyl_paths_sorted,
            derivative_info=derivative_info,
        )

        radius = float(self.radius)
        radius_plane = collapsed_setup.radius_plane
        result = _zero_vjps(paths)
        vjp_radius = float(vjps_cyl.get(("radius",), 0.0))

        grad_center = np.asarray(vjps_cyl.get(_TRANSLATION_PATH, np.zeros(3))).copy()
        grad_center[axis_idx] = vjp_radius * (collapsed_setup.delta / radius_plane)

        for path in paths:
            if path == ("radius",):
                result[path] = vjp_radius * (radius / radius_plane)
            elif path == _TRANSLATION_PATH:
                result[path] = tuple(grad_center.tolist())
            elif path[0] == "center":
                result[path] = float(grad_center[path[1]])

        return result

    def _edge_length_on_unit_sphere(
        self, max_edge_length: float | None = _DEFAULT_EDGE_FRACTION
    ) -> float | None:
        """Convert ``max_edge_length`` in μm to unit-sphere coordinates."""
        max_edge_length = _DEFAULT_EDGE_FRACTION if max_edge_length is None else max_edge_length
        radius = float(self.radius)
        if radius <= 0.0:
            return None
        return max_edge_length / radius

    def _triangulated_surface(
        self,
        *,
        max_edge_length: float | None = None,
        subdivisions: int | None = None,
    ) -> np.ndarray:
        """Return physical triangles for the surface discretization. Pass either max_edge_length or subdivisions."""
        max_edge_length_unit = None
        if subdivisions is None:
            max_edge_length_unit = self._edge_length_on_unit_sphere(max_edge_length)

        unit_tris = self._unit_sphere_triangles(
            target_edge_length=max_edge_length_unit,
            subdivisions=subdivisions,
        )

        radius = float(get_static(self.radius))
        center = np.asarray(self.center, dtype=float)
        return radius * unit_tris + center

    def _unit_sphere_triangles(
        self,
        *,
        target_edge_length: float | None = None,
        subdivisions: int | None = None,
    ) -> np.ndarray:
        """Return cached unit-sphere triangles. Pass either target_edge_length or subdivisions."""
        if target_edge_length is not None and subdivisions is not None:
            raise ValueError("Specify either target_edge_length OR subdivisions, not both.")
        if subdivisions is None:
            subdivisions = self._subdivisions_for_edge(target_edge_length)
        return icosphere_triangles(subdivisions)

    def _subdivisions_for_edge(self, target_edge_length: float | None) -> int:
        subdivisions, clipped = icosphere_subdivisions(
            target_edge_length, maximum=_MAX_ICOSPHERE_SUBDIVISIONS
        )
        if clipped:
            log.warning(
                f"Requested sphere mesh edge length {target_edge_length:.3e} μm requires more than "
                f"{_MAX_ICOSPHERE_SUBDIVISIONS} subdivisions. "
                "Clipping to the finest available mesh.",
                log_once=True,
            )
        return subdivisions

    @staticmethod
    def _tangent_basis_from_normals(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Construct orthonormal tangential bases for each normal vector (vectorized)."""

        dtype = normals.dtype
        tol = np.finfo(dtype).eps

        # Normalize normals (in case they are not perfectly unit length).
        n_norm = np.linalg.norm(normals, axis=1)
        n = normals / np.maximum(n_norm, tol)[:, None]

        # Pick a reference axis least aligned with each normal: argmin(|nx|,|ny|,|nz|).
        ref_idx = np.argmin(np.abs(n), axis=1)
        ref = np.zeros_like(n)
        ref[np.arange(n.shape[0]), ref_idx] = 1.0

        basis1 = np.cross(n, ref)
        b1_norm = np.linalg.norm(basis1, axis=1)
        basis1 = basis1 / np.maximum(b1_norm, tol)[:, None]

        basis2 = np.cross(n, basis1)
        b2_norm = np.linalg.norm(basis2, axis=1)
        basis2 = basis2 / np.maximum(b2_norm, tol)[:, None]

        return basis1, basis2


UNIT_SPHERE = Sphere(center=(0.0, 0.0, 0.0), radius=1.0)


class Cylinder(base.Centered, base.Circular, base.Planar):
    """Cylindrical geometry with optional sidewall angle along axis
    direction. When ``sidewall_angle`` is nonzero, the shape is a
    conical frustum or a cone.

    Example
    -------
    >>> c = Cylinder(center=(1,2,3), radius=2, length=5, axis=2)

    See Also
    --------

    **Notebooks**

    * `THz integrated demultiplexer/filter based on a ring resonator <../../../notebooks/THzDemultiplexerFilter.html>`_
    * `Photonic crystal waveguide polarization filter <../../../notebooks/PhotonicCrystalWaveguidePolarizationFilter.html>`_
    """

    _traced_supported_paths: ClassVar[tuple[PathType, ...]] = traced_paths(
        "length",
        "radius",
        "sidewall_angle",
        *indexed_traced_paths("center", 3),
    )

    # Provide more explanations on where radius is defined
    radius: TracedSize1D = Field(
        title="Radius",
        description="Radius of geometry at the ``reference_plane``.",
        json_schema_extra={"units": MICROMETER},
    )

    length: TracedSize1D = Field(
        title="Length",
        description="Defines thickness of cylinder along axis dimension.",
        json_schema_extra={"units": MICROMETER},
    )

    def to_polyslab(
        self, num_pts_circumference: int = _N_PTS_CYLINDER_POLYSLAB, **kwargs: Any
    ) -> PolySlab:
        """Convert instance of ``Cylinder`` into a discretized version using ``PolySlab``.

        Parameters
        ----------
        num_pts_circumference : int = 51
            Number of points in the circumference of the discretized polyslab.
        **kwargs:
            Extra keyword arguments passed to ``PolySlab()``, such as ``dilation``.

        Returns
        -------
        PolySlab
            Extruded polygon representing a discretized version of the cylinder.
        """

        return PolySlab(
            vertices=self._core.circle_vertices(num_pts_circumference),
            axis=self.axis,
            slab_bounds=self._core.slab_bounds,
            sidewall_angle=self.sidewall_angle,
            reference_plane=self.reference_plane,
            **kwargs,
        )

    def _points_unit_circle(
        self, num_pts_circumference: int = _N_PTS_CYLINDER_POLYSLAB
    ) -> np.ndarray:
        """Set of x and y points for the unit circle when discretizing cylinder as a polyslab."""
        return unit_circle(num_pts_circumference)

    def _num_pts_circumference(self, material_wavelength: float, points_per_wavelength: int) -> int:
        """Circumference discretization count for the equivalent polyslab."""
        circumference = 2 * np.pi * self.radius
        wvls_in_circumference = circumference / material_wavelength
        num_pts_circumference = int(np.ceil(points_per_wavelength * wvls_in_circumference))
        num_pts_circumference = max(3, num_pts_circumference)
        # Preserve antipodal and coordinate-axis reflection pairs in the circle quadrature.
        num_pts_circumference += num_pts_circumference % 2
        return num_pts_circumference

    def _polyslab_derivative_paths(self, paths: list[PathType]) -> set[PathType]:
        """Map requested Cylinder derivative paths to equivalent PolySlab paths."""
        ps_paths = set()
        for path in paths:
            if path == _TRANSLATION_PATH or path[0] == "center":
                ps_paths.add(_TRANSLATION_PATH)
            elif path == ("length",):
                ps_paths.update({("slab_bounds", 0), ("slab_bounds", 1)})
            elif path == ("radius",):
                ps_paths.add(("vertices",))
            elif path == ("sidewall_angle",):
                ps_paths.add(("sidewall_angle",))
        return ps_paths

    def _make_adjoint_sample_sets(
        self, paths: list[PathType], ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> dict[PathType, SurfaceSampleSet]:
        """Generate sample sets through the equivalent polyslab.

        The canonical keys are the equivalent polyslab's keys. The circumference
        discretization count is stamped into every set's metadata so consumption can
        rebuild the identical polyslab: recomputing it from backward-pass data could
        drift from the generation-time discretization and silently corrupt the
        vertex-to-parameter scatter.
        """
        if ctx.material_wavelength is None:
            raise AdjointError(
                "'Cylinder' adjoint sample-set generation requires 'material_wavelength' on "
                "the sampling context."
            )
        num_pts_circumference = self._num_pts_circumference(
            ctx.material_wavelength, settings.points_per_wavelength
        )
        polyslab = self.to_polyslab(num_pts_circumference=num_pts_circumference)
        ps_paths = sorted(self._polyslab_derivative_paths(paths), key=str)

        from tidy3d.em.translate.sample_sets import circular_cross_section_metadata

        sample_sets = polyslab._make_adjoint_sample_sets(paths=ps_paths, ctx=ctx, settings=settings)
        # every non-empty polyslab set carries typed metadata; empty sets carry none and
        # are skipped by every consumption path, so only non-empty sets are stamped
        return {
            key: (
                sample_set.updated_copy(
                    metadata=circular_cross_section_metadata(
                        sample_set.metadata, num_pts_circumference
                    )
                )
                if sample_set.num_points > 0
                else sample_set
            )
            for key, sample_set in sample_sets.items()
        }

    def _compute_derivatives_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
    ) -> AutogradFieldMap:
        """Compute cylinder derivatives by consuming the equivalent polyslab's sets."""
        ps_paths = sorted(self._polyslab_derivative_paths(paths), key=str)

        # every non-empty set was stamped at generation; all-empty sets are generation's
        # explicit statement that nothing contributes, so no polyslab needs rebuilding
        first_set = next((ss for ss in sample_sets.values() if ss.num_points > 0), None)
        if first_set is None:
            return _zero_vjps(paths)
        from tidy3d.em.translate.sample_sets import (
            CircularCrossSectionMetadataBase,
            typed_sample_set_metadata,
        )

        metadata = typed_sample_set_metadata(
            first_set, CircularCrossSectionMetadataBase, "Cylinder"
        )
        num_pts_circumference = metadata.num_pts_circumference

        polyslab = self.to_polyslab(num_pts_circumference=num_pts_circumference)
        vjps_polyslab = polyslab._compute_derivatives_from_sample_sets(
            sample_sets=sample_sets, paths=list(ps_paths), derivative_info=derivative_info
        )
        # the radius is a dilation of the cross section: its collar velocity keeps growing
        # like rho/R away from the sidewall, so the vertex forces that map onto the radius
        # are re-evaluated with that expansion (translations keep the rigid forces above)
        vjps_dilation = vjps_polyslab
        if ("radius",) in paths and derivative_info.point_force_moments:
            expansion_rate = 1.0 / float(get_static(self.radius))
            moments = derivative_info.point_force_moments
            vjps_dilation = polyslab._compute_derivatives_from_sample_sets(
                sample_sets=sample_sets,
                paths=[("vertices",)],
                derivative_info=replace(
                    derivative_info,
                    point_forces={
                        key: forces + expansion_rate * moments[key] if key in moments else forces
                        for key, forces in derivative_info.point_forces.items()
                    },
                    point_force_moments={},
                ),
            )

        vjps = {}
        if _TRANSLATION_PATH in paths:
            vjps[_TRANSLATION_PATH] = vjps_polyslab[_TRANSLATION_PATH]

        for path in paths:
            if path == ("length",):
                vjp_bottom = vjps_polyslab.get(("slab_bounds", 0), 0.0)
                vjp_top = vjps_polyslab.get(("slab_bounds", 1), 0.0)
                vjps[path] = 0.5 * (vjp_top - vjp_bottom)

            elif path == ("radius",):
                # transform polyslab vertices derivatives into radius derivative
                xs_, ys_ = self._points_unit_circle(num_pts_circumference=num_pts_circumference)
                if ("vertices",) not in vjps_dilation:
                    vjps[path] = 0.0
                else:
                    vjps_vertices_xs, vjps_vertices_ys = vjps_dilation[("vertices",)].T
                    vjp_xs = np.sum(xs_ * vjps_vertices_xs)
                    vjp_ys = np.sum(ys_ * vjps_vertices_ys)
                    vjps[path] = vjp_xs + vjp_ys

            elif path[0] == "center":
                vjps[path] = vjps_polyslab[_TRANSLATION_PATH][path[1]]

            elif path == ("sidewall_angle",):
                # direct mapping: cylinder angle equals polyslab angle
                vjps[path] = vjps_polyslab.get(("sidewall_angle",), 0.0)

        return vjps

    @property
    def center_axis(self) -> Any:
        """Gets the position of the center of the geometry in the out of plane dimension."""
        z0, _ = self.pop_axis(self.center, axis=self.axis)
        return z0

    @property
    def length_axis(self) -> float:
        """Gets the length of the geometry along the out of plane dimension."""
        return self.length

    @cached_property
    def _normal_2dmaterial(self) -> Axis:
        """Get the normal to the given geometry, checking that it is a 2D geometry."""
        if self.length != 0:
            raise ValidationError("'Medium2D' requires the 'Cylinder' length to be zero.")
        return self.axis

    def _update_from_bounds(self, bounds: tuple[float, float], axis: Axis) -> Cylinder:
        """Returns an updated geometry which has been transformed to fit within ``bounds``
        along the ``axis`` direction."""
        if axis != self.axis:
            raise ValueError(
                f"'_update_from_bounds' may only be applied along axis '{self.axis}', "
                f"but was given axis '{axis}'."
            )
        new_center = list(self.center)
        new_center[axis] = (bounds[0] + bounds[1]) / 2
        new_length = bounds[1] - bounds[0]
        return self.updated_copy(center=tuple(new_center), length=new_length)

    @staticmethod
    def _bulk_intersections_plane(
        cylinders: list[Cylinder], axis: Axis, position: float
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Vectorized ``intersections_plane(section_tolerance_2d=True)`` for many cylinders.

        Returns the indices of the cylinders cut by the plane with their circular cross sections,
        and the indices left to the scalar method (cut along their side, sloped sidewalls or zero
        length). Raises ``TypeError`` or ``ValueError`` for traced cylinder parameters.
        """
        values = np.fromiter(
            chain.from_iterable(
                (*c.center, c.radius, c.length, c.sidewall_angle, c.axis) for c in cylinders
            ),
            dtype=float,
            count=7 * len(cylinders),
        ).reshape(len(cylinders), 7)
        center, radius, length, sidewall_angle, cylinder_axis = (
            values[:, :3],
            values[:, 3],
            values[:, 4],
            values[:, 5],
            values[:, 6],
        )
        scalar = (cylinder_axis != axis) | (sidewall_angle != 0) | (np.abs(length) <= fp_eps)
        z0 = center[:, axis]
        cut = ~scalar & (z0 - length / 2 <= position) & (position <= z0 + length / 2) & (radius > 0)
        index = np.flatnonzero(cut)
        h, v = (i for i in range(3) if i != axis)
        points = shapely.points(center[index, h], center[index, v])
        sections = shapely.buffer(
            points, radius[index], quad_segs=N_SHAPELY_QUAD_SEGS_VISUALIZATION
        )
        return index, sections, np.flatnonzero(scalar)

    @cached_property
    def radius_bottom(self) -> float:
        """radius of bottom"""
        return self._core.radius_at(self.center_axis - self.finite_length_axis / 2)

    @cached_property
    def radius_top(self) -> float:
        """radius of bottom"""
        return self._core.radius_at(self.center_axis + self.finite_length_axis / 2)

    @cached_property
    def radius_max(self) -> float:
        """max(radius of top, radius of bottom)"""
        return self._core.radius_max

    @cached_property
    def radius_min(self) -> float:
        """min(radius of top, radius of bottom). It can be negative for a large
        sidewall angle.
        """
        return self._core.radius_min
