"""Abstract and primitive geometry base classes."""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING, Any, ClassVar

import autograd.numpy as np
import shapely
from flexcompute.geometry.base import padded_bounds, surface_boxes
from pydantic import Field

from tidy3d.components.autograd import TracedSize, get_static
from tidy3d.components.autograd.path_utils import (
    indexed_traced_paths,
    traced_paths,
)
from tidy3d.components.autograd.types import PathType
from tidy3d.components.base import cached_property
from tidy3d.components.geometry.float_utils import increment_float
from tidy3d.components.types import Axis, Coordinate  # noqa: TC
from tidy3d.components.viz.arrows import plot_arrow
from tidy3d.components.viz.styles import ARROW_LENGTH, arrow_style
from tidy3d.constants import MICROMETER, fp_eps
from tidy3d.exceptions import (
    AdjointError,
    SetupError,
    ValidationError,
)

from .abstract_primitives import Centered, SimplePlaneIntersection
from .core import _BOX_FACES, _TRANSLATION_PATH, at_core

if TYPE_CHECKING:
    import pydantic
    from numpy.typing import NDArray
    from typing_extensions import Self

    from tidy3d.components.autograd import AutogradFieldMap
    from tidy3d.components.autograd.derivative_terms import ShapeDerivativeContext
    from tidy3d.components.autograd.types import GeometryAdjointSettings
    from tidy3d.components.types import (
        Ax,
        Shapely,
        Size,
    )
    from tidy3d.em.translate.sample_sets import SamplingContext, SurfaceSampleSet

    from .core import Geometry


class Box(SimplePlaneIntersection, Centered):
    """Rectangular prism.
       Also base class for :class:`.Simulation`, :class:`Monitor`, and :class:`Source`.

    Example
    -------
    >>> b = Box(center=(1,2,3), size=(2,2,2))
    """

    _traced_supported_paths: ClassVar[tuple[PathType, ...]] = traced_paths(
        "center",
        "size",
        *indexed_traced_paths("center", 3),
        *indexed_traced_paths("size", 3),
    )

    size: TracedSize = Field(
        title="Size",
        description="Size in x, y, and z directions.",
        json_schema_extra={"units": MICROMETER},
    )

    @classmethod
    def from_bounds(cls, rmin: Coordinate, rmax: Coordinate, **kwargs: Any) -> Self:
        """Constructs a :class:`~tidy3d.Box` from minimum and maximum coordinate bounds

        Parameters
        ----------
        rmin : tuple[float, float, float]
            (x, y, z) coordinate of the minimum values.
        rmax : tuple[float, float, float]
            (x, y, z) coordinate of the maximum values.

        Example
        -------
        >>> b = Box.from_bounds(rmin=(-1, -2, -3), rmax=(3, 2, 1))
        """

        center = tuple(cls._get_center(pt_min, pt_max) for pt_min, pt_max in zip(rmin, rmax))
        size = tuple((pt_max - pt_min) for pt_min, pt_max in zip(rmin, rmax))
        return cls(center=center, size=size, **kwargs)

    @cached_property
    def _normal_axis(self) -> Axis:
        """Axis normal to the Box. Errors if box is not planar."""
        if self.size.count(0.0) != 1:
            raise ValidationError(
                f"Tried to get 'normal_axis' of 'Box' that is not planar. Given 'size={self.size}.'"
            )
        return self.size.index(0.0)

    @classmethod
    def surfaces(cls, size: Size, center: Coordinate, **kwargs: Any) -> list[Self]:
        """Returns a list of 6 :class:`~tidy3d.Box` instances corresponding to each surface of a 3D volume.
        The output surfaces are stored in the order [x-, x+, y-, y+, z-, z+], where x, y, and z
        denote which axis is perpendicular to that surface, while "-" and "+" denote the direction
        of the normal vector of that surface. If a name is provided, each output surface's name
        will be that of the provided name appended with the above symbols. E.g., if the provided
        name is "box", the x+ surfaces's name will be "box_x+".

        Parameters
        ----------
        size : tuple[float, float, float]
            Size of object in x, y, and z directions.
        center : tuple[float, float, float]
            Center of object in x, y, and z.

        Example
        -------
        >>> b = Box.surfaces(size=(1, 2, 3), center=(3, 2, 1))
        """
        try:
            faces = surface_boxes(center, size)
        except ValueError as error:
            raise SetupError(str(error)) from None

        name_base = kwargs.pop("name", "")
        kwargs.pop("normal_dir", None)

        surfaces = []
        for surface_key, face_center, face_size in faces:
            if "normal_dir" in cls.model_fields:
                kwargs["normal_dir"] = surface_key[-1]

            if "name" in cls.model_fields:
                kwargs["name"] = name_base + "_" + surface_key

            surfaces.append(cls(center=face_center, size=face_size, **kwargs))

        return surfaces

    @classmethod
    def surfaces_with_exclusion(cls, size: Size, center: Coordinate, **kwargs: Any) -> list[Self]:
        """Returns a list of 6 :class:`~tidy3d.Box` instances corresponding to each surface of a 3D volume.
        The output surfaces are stored in the order [x-, x+, y-, y+, z-, z+], where x, y, and z
        denote which axis is perpendicular to that surface, while "-" and "+" denote the direction
        of the normal vector of that surface. If a name is provided, each output surface's name
        will be that of the provided name appended with the above symbols. E.g., if the provided
        name is "box", the x+ surfaces's name will be "box_x+". If ``kwargs`` contains an
        ``exclude_surfaces`` parameter, the returned list of surfaces will not include the excluded
        surfaces. Otherwise, the behavior is identical to that of ``surfaces()``.

        Parameters
        ----------
        size : tuple[float, float, float]
            Size of object in x, y, and z directions.
        center : tuple[float, float, float]
            Center of object in x, y, and z.

        Example
        -------
        >>> b = Box.surfaces_with_exclusion(
        ...     size=(1, 2, 3), center=(3, 2, 1), exclude_surfaces=["x-"]
        ... )
        """
        exclude_surfaces = kwargs.pop("exclude_surfaces", None)
        surfaces = cls.surfaces(size=size, center=center, **kwargs)
        if exclude_surfaces:
            surface_keys = [surface_key for surface_key, _, _ in surface_boxes(center, size)]
            exclude_surfaces = set(exclude_surfaces)
            surfaces = [
                surf
                for surf, surface_key in zip(surfaces, surface_keys)
                if surface_key not in exclude_surfaces
            ]
        return surfaces

    @at_core
    def intersections_with(
        self,
        other: Geometry,
        cleanup: bool = True,
        quad_segs: int | None = None,
        section_tolerance_2d: bool = False,
    ) -> list[Shapely]:
        """Returns list of shapely geometries representing the intersections of the geometry with
        this 2D box.

        Parameters
        ----------
        other : :class:`~tidy3d.Geometry`
            Geometry to intersect with.
        cleanup : bool = True
            If True, applies precision-grid cleanup and boundary simplification;
            features that collapse on the grid are discarded.
        quad_segs : Optional[int] = None
            Number of segments used to discretize circular shapes. If ``None``, uses
            high-quality visualization settings.
        section_tolerance_2d : bool = False
            See :meth:`Geometry.intersections_plane`.

        Returns
        -------
        list[shapely.geometry.base.BaseGeometry]
            List of 2D shapes that intersect this 2D box.
            For more details refer to
            `Shapely's Documentation <https://shapely.readthedocs.io/en/stable/project.html>`_.
        """

        # Verify 2D
        if self.size.count(0.0) != 1:
            raise ValidationError(
                "Intersections with other geometry are only calculated from a 2D box."
            )

        return self._core.intersections_with(
            other._core,
            cleanup=cleanup,
            quad_segs=quad_segs,
            section_tolerance_2d=section_tolerance_2d,
        )

    @staticmethod
    def _bulk_intersections_plane(
        boxes: list[Box], axis: Axis, position: float
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Vectorized ``intersections_plane(section_tolerance_2d=True)`` for many boxes.

        Returns the indices of the boxes cut by the plane with their rectangular cross sections,
        and the indices of the boxes left to the scalar method (zero thickness or degenerate).
        Raises ``TypeError`` or ``ValueError`` for traced box parameters.
        """
        values = np.fromiter(
            chain.from_iterable((*box.center, *box.size) for box in boxes),
            dtype=float,
            count=6 * len(boxes),
        ).reshape(len(boxes), 6)
        center, size = values[:, :3], values[:, 3:]
        h, v = (i for i in range(3) if i != axis)
        minx, maxx = center[:, h] - size[:, h] / 2, center[:, h] + size[:, h] / 2
        miny, maxy = center[:, v] - size[:, v] / 2, center[:, v] + size[:, v] / 2
        z0, length = center[:, axis], size[:, axis]
        scalar = (np.abs(length) <= fp_eps) | (np.abs(minx - maxx) <= 1e-8 + 1e-5 * np.abs(maxx))
        cut = (
            ~scalar
            & (z0 - length / 2 <= position)
            & (position <= z0 + length / 2)
            & ~(np.abs(z0 - position) > length / 2 + fp_eps)
        )
        index = np.flatnonzero(cut)
        sections = shapely.box(minx[index], miny[index], maxx[index], maxy[index])
        return index, sections, np.flatnonzero(scalar)

    def slightly_enlarged_copy(self) -> Box:
        """Box size slightly enlarged around machine precision."""
        size = [increment_float(orig_length, 1) for orig_length in self.size]
        return self.updated_copy(size=size)

    def padded_copy(
        self,
        x: tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat] | None = None,
        y: tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat] | None = None,
        z: tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat] | None = None,
    ) -> Box:
        """Created a padded copy of a :class:`~tidy3d.Box` instance.

        Parameters
        ----------
        x : Optional[tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat]] = None
            Padding sizes at the left and right boundaries of the box along x-axis.
        y : Optional[tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat]] = None
            Padding sizes at the left and right boundaries of the box along y-axis.
        z : Optional[tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat]] = None
            Padding sizes at the left and right boundaries of the box along z-axis.

        Returns
        -------
        Box
            Padded instance of :class:`~tidy3d.Box`.
        """
        rmin, rmax = padded_bounds(self.bounds, x, y, z)
        return Box.from_bounds(rmin=rmin, rmax=rmax)

    @cached_property
    def geometry(self) -> Box:
        """:class:`~tidy3d.Box` representation of self (used for subclasses of Box).

        Returns
        -------
        :class:`~tidy3d.Box`
            Instance of :class:`~tidy3d.Box` representing self's geometry.
        """
        return Box(center=self.center, size=self.size)

    @cached_property
    def _normal_2dmaterial(self) -> Axis:
        """Get the normal to the given geometry, checking that it is a 2D geometry."""
        if np.count_nonzero(self.size) != 2:
            raise ValidationError(
                "'Medium2D' requires exactly one of the 'Box' dimensions to have size zero."
            )
        return self.size.index(0)

    def _update_from_bounds(self, bounds: tuple[float, float], axis: Axis) -> Box:
        """Returns an updated geometry which has been transformed to fit within ``bounds``
        along the ``axis`` direction."""
        new_center = list(self.center)
        new_center[axis] = (bounds[0] + bounds[1]) / 2
        new_size = list(self.size)
        new_size[axis] = bounds[1] - bounds[0]
        return self.updated_copy(center=tuple(new_center), size=tuple(new_size))

    def _plot_arrow(
        self,
        direction: tuple[float, float, float],
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        color: str | None = None,
        alpha: float | None = None,
        bend_radius: float | None = None,
        bend_axis: Axis = None,
        both_dirs: bool = False,
        ax: Ax = None,
        arrow_base: Coordinate = None,
    ) -> Ax:
        """Adds an arrow to the axis if with options if certain conditions met.

        Parameters
        ----------
        direction: tuple[float, float, float]
            Normalized vector describing the arrow direction.
        x : float = None
            Position of plotting plane in x direction.
        y : float = None
            Position of plotting plane in y direction.
        z : float = None
            Position of plotting plane in z direction.
        color : str = None
            Color of the arrow.
        alpha : float = None
            Opacity of the arrow (0, 1)
        bend_radius : float = None
            Radius of curvature for this arrow.
        bend_axis : Axis = None
            Axis of curvature of ``bend_radius``.
        both_dirs : bool = False
            If True, plots an arrow pointing in direction and one in -direction.
        arrow_base : :class:`.Coordinate` = None
            Custom base of the arrow. Uses the geometry's center if not provided.

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The matplotlib axes with the arrow added.
        """
        plot_axis, _ = self.parse_xyz_kwargs(x=x, y=y, z=z)
        _, (dx, dy) = self.pop_axis(direction, axis=plot_axis)

        # conditions to check to determine whether to plot arrow, taking into account the
        # possibility of a custom arrow base
        arrow_intersecting_plane = (
            len(self.intersections_plane(x=x, y=y, z=z, section_tolerance_2d=True)) > 0
        )
        center = self.center
        if arrow_base:
            arrow_intersecting_plane = arrow_intersecting_plane and any(
                a == b for a, b in zip(arrow_base, [x, y, z])
            )
            center = arrow_base

        components_in_plane = any(not np.isclose(component, 0) for component in (dx, dy))

        # plot if arrow in plotting plane and some non-zero component can be displayed.
        if arrow_intersecting_plane and components_in_plane:
            _, (x0, y0) = self.pop_axis(center, axis=plot_axis)
            plot_arrow(
                ax,
                (x0, y0),
                (dx, dy),
                arrow_style=arrow_style(),
                length=ARROW_LENGTH,
                color=color,
                alpha=alpha,
                bend_radius=bend_radius if bend_axis == plot_axis else None,
                both_directions=both_dirs,
            )

        return ax

    """ Autograd code """

    @staticmethod
    def _face_axes_for_paths(paths: list[PathType]) -> tuple[Axis, ...]:
        """Normal axes of the faces that move along their normal for the traced paths.

        Indexed ``center``/``size`` paths move only the faces normal to their axis; a
        whole-tuple path or a translation moves all of them.
        """
        if all(len(path) > 1 for path in paths):
            return tuple(sorted({path[1] for path in paths}))
        return (0, 1, 2)

    def _make_adjoint_sample_sets(
        self, paths: list[PathType], ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> dict[PathType, SurfaceSampleSet]:
        """Generate face sample sets under canonical ``("faces", min_max_index, axis)`` keys.

        A box that can touch PEC samples all six faces whatever subset of paths is traced:
        every face is a closest-point target of the collar (exterior stress sleeve) and
        carries tangential surface velocity for the size and center parameters of the
        other axes. Otherwise forces are normal-only, so only the faces normal to a traced
        axis contribute and only those are sampled. A face outside the simulation domain
        or collapsed by clipping carries an explicit empty set (zero gradient). The face
        sets serve both the ``center`` and ``size`` derivative paths.
        """
        from tidy3d.em.translate.sample_sets import SurfaceSampleSet

        axes = range(3) if ctx.pec_contact else self._face_axes_for_paths(paths)
        sample_sets = {}
        for min_max_index in (0, 1):
            for axis_normal in axes:
                sample_set = self._make_face_sample_set(
                    min_max_index=min_max_index,
                    axis_normal=axis_normal,
                    ctx=ctx,
                )
                if sample_set is None:
                    sample_set = SurfaceSampleSet.empty()
                sample_sets[(_BOX_FACES, min_max_index, axis_normal)] = sample_set

        return sample_sets

    def _compute_derivatives_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
    ) -> AutogradFieldMap:
        """Compute ``center``/``size`` derivatives from pre-generated face sample sets.

        Every face sample ``p`` with force ``F_p`` contributes ``v . F_p`` with the box's
        parametric surface velocity: ``e_i`` for ``center_i`` and ``(p_i - c_i)/size_i e_i``
        for ``size_i`` (``±1/2 n_i e_i`` on a collapsed axis). Tangential components on
        the faces of the other axes vanish for boundary-integrand forces and carry the
        edge motion for collar forces.
        """
        center = np.array([get_static(value) for value in self.center], dtype=float)
        size = np.array([get_static(value) for value in self.size], dtype=float)
        expected_keys = {
            (_BOX_FACES, min_max_index, axis_normal)
            for min_max_index in (0, 1)
            for axis_normal in self._face_axes_for_paths(paths)
        }
        missing = expected_keys - set(sample_sets)
        if missing:
            raise AdjointError(
                f"'Box' sample sets are missing the canonical {sorted(missing)} keys required "
                f"by derivative paths {tuple(paths)}; got keys {tuple(sample_sets)}."
            )

        vjp_center = np.zeros(3)
        vjp_size = np.zeros(3)
        for key in sorted(sample_sets):
            sample_set = sample_sets[key]
            if sample_set.num_points == 0:
                continue  # explicit zero contribution
            forces = self._sample_set_forces(derivative_info, key)
            points = np.asarray(sample_set.points.values, dtype=float)
            normals = np.asarray(sample_set.normals.values, dtype=float)
            vjp_center += np.sum(forces, axis=0)
            for axis in range(3):
                if size[axis] > 0.0:
                    speed = (points[:, axis] - center[axis]) / size[axis]
                else:
                    speed = 0.5 * normals[:, axis]
                vjp_size[axis] += np.sum(forces[:, axis] * speed)

        vjps_center_size = {
            "center": tuple(vjp_center.tolist()),
            "size": tuple(vjp_size.tolist()),
        }

        # store only the gradients asked for in 'field_paths'
        derivative_map = {}
        for field_path in paths:
            if field_path == _TRANSLATION_PATH:
                derivative_map[field_path] = vjps_center_size["center"]
                continue
            field_name, *index = field_path

            if field_name in vjps_center_size:
                # if the vjp calls for a specific index into the tuple
                if index and len(index) == 1:
                    index = int(index[0])
                    if field_path not in derivative_map:
                        derivative_map[field_path] = vjps_center_size[field_name][index]

                # otherwise, just grab the whole array
                else:
                    derivative_map[field_path] = vjps_center_size[field_name]

        return derivative_map

    def _make_face_sample_set(
        self,
        min_max_index: int,
        axis_normal: Axis,
        ctx: SamplingContext,
    ) -> SurfaceSampleSet | None:
        """Generate the surface samples for one face, or ``None`` if it contributes none.

        The face's identity is carried by its canonical key ``("faces", min_max_index,
        axis_normal)``; the set itself holds only samples and quadrature weights.
        """
        from tidy3d.em.translate.sample_sets import SurfaceSampleSet

        _, axis_perp = self.pop_axis((0, 1, 2), axis=axis_normal)

        # First, check if the face is outside the simulation domain in which case the
        # face contributes no samples (zero gradient).
        bounds_normal, _ = self.pop_axis(np.array(ctx.bounds).T, axis=axis_normal)
        coord_normal_face = bounds_normal[min_max_index]

        if min_max_index == 0:
            if coord_normal_face < ctx.simulation_bounds[0][axis_normal]:
                return None
        else:
            if coord_normal_face > ctx.simulation_bounds[1][axis_normal]:
                return None

        intersect_min, intersect_max = map(np.asarray, ctx.bounds_intersect)
        extents = intersect_max - intersect_min
        _, intersect_min_perp = self.pop_axis(np.array(intersect_min), axis=axis_normal)
        _, intersect_max_perp = self.pop_axis(np.array(intersect_max), axis=axis_normal)

        is_2d_map = []
        for axis_idx in range(3):
            if axis_idx == axis_normal:
                continue
            is_2d_map.append(np.isclose(extents[axis_idx], 0.0))

        if np.all(is_2d_map):
            return None

        is_2d = np.any(is_2d_map)
        pec_flat_perp_dims = (False, False)

        # Build point grid
        adaptive_spacing = ctx.spacing

        def spacing_to_grid_points(
            spacing: float, min_coord: float, max_coord: float
        ) -> NDArray[float]:
            N = np.maximum(3, 1 + int((max_coord - min_coord) / spacing))

            points = np.linspace(min_coord, max_coord, N)
            centers = 0.5 * (points[0:-1] + points[1:])

            return centers

        def verify_integration_interval(bound: tuple[float, float]) -> bool:
            # assume the bounds should not be equal or else this integration interval
            # would be the flat dimension of a 2D geometry.
            return bound[1] > bound[0]

        def compute_integration_weight(grid_points: NDArray[float]) -> float:
            grid_spacing = grid_points[1] - grid_points[0]
            if grid_spacing == 0.0:
                integration_weight = 1.0 / len(grid_points)
            else:
                integration_weight = grid_points[1] - grid_points[0]

            return integration_weight

        if is_2d:
            # build 1D grid for sampling points along the face, which is an edge in the 2D case
            zero_dim = np.where(is_2d_map)[0][0]
            pec_flat_perp_dims = (zero_dim == 0, zero_dim == 1)
            # zero dim is one of the perpendicular directions, so the other perpendicular direction
            # is the nonzero dimension
            nonzero_dim = 1 - zero_dim

            # clip at simulation bounds for integration dimension
            integration_bounds_perp = (
                intersect_min_perp[nonzero_dim],
                intersect_max_perp[nonzero_dim],
            )

            if not verify_integration_interval(integration_bounds_perp):
                return None

            grid_points_linear = spacing_to_grid_points(
                adaptive_spacing, integration_bounds_perp[0], integration_bounds_perp[1]
            )
            integration_weight = compute_integration_weight(grid_points_linear)

            grid_points = np.repeat(np.expand_dims(grid_points_linear.copy(), 1), 3, axis=1)

            # place the sample points on the face
            grid_points[:, axis_perp[nonzero_dim]] = grid_points_linear
            grid_points[:, axis_perp[zero_dim]] = intersect_min_perp[zero_dim]
            grid_points[:, axis_normal] = coord_normal_face
        else:
            # build 3D grid for sampling points along the face

            # clip at simulation bounds for each integration dimension
            integration_bounds_perp = (
                (intersect_min_perp[0], intersect_max_perp[0]),
                (intersect_min_perp[1], intersect_max_perp[1]),
            )

            if not np.all([verify_integration_interval(b) for b in integration_bounds_perp]):
                return None

            grid_points_perp_1 = spacing_to_grid_points(
                adaptive_spacing, integration_bounds_perp[0][0], integration_bounds_perp[0][1]
            )
            grid_points_perp_2 = spacing_to_grid_points(
                adaptive_spacing, integration_bounds_perp[1][0], integration_bounds_perp[1][1]
            )
            integration_weight = compute_integration_weight(
                grid_points_perp_1
            ) * compute_integration_weight(grid_points_perp_2)

            mesh_perp1, mesh_perp2 = np.meshgrid(grid_points_perp_1, grid_points_perp_2)

            zip_perp_coords = np.array(list(zip(mesh_perp1.flatten(), mesh_perp2.flatten())))

            grid_points = np.pad(zip_perp_coords.copy(), ((0, 0), (1, 0)), mode="constant")

            # place the sample points on the face
            grid_points[:, axis_perp[0]] = zip_perp_coords[:, 0]
            grid_points[:, axis_perp[1]] = zip_perp_coords[:, 1]
            grid_points[:, axis_normal] = coord_normal_face

        normals = np.zeros_like(grid_points)
        perps1 = np.zeros_like(grid_points)
        perps2 = np.zeros_like(grid_points)

        normals[:, axis_normal] = -1 if (min_max_index == 0) else 1
        perps1[:, axis_perp[0]] = 1
        perps2[:, axis_perp[1]] = 1

        return SurfaceSampleSet.from_arrays(
            points=grid_points,
            normals=normals,
            perps1=perps1,
            perps2=perps2,
            weights=np.full(len(grid_points), integration_weight),
            pec_flat_perp_dims=pec_flat_perp_dims,
        )


"""Compound subclasses"""


"""Compound subclasses"""
