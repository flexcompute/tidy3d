"""Geometry extruded from polygonal shapes."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar

import autograd.numpy as np
import shapely
from autograd import make_vjp
from flexcompute.geometry import gds as core_gds
from flexcompute.geometry import polygons
from flexcompute.geometry.base import warnings_to
from flexcompute.geometry.polyslab import SlabRuleError
from flexcompute.geometry.validation.polyslab import (
    DILATION_HEALED,
    DILATION_SELF_INTERSECTING,
    FULLY_ERODED,
    validate_polyslab,
)
from numpy.polynomial.legendre import leggauss as _leggauss
from pydantic import Field, model_validator

from tidy3d.components.autograd import TracedArrayFloat1D, TracedArrayFloat2D, get_static
from tidy3d.components.autograd.path_utils import traced_paths
from tidy3d.components.autograd.types import PathType, TracedFloat
from tidy3d.components.autograd.utils import hasbox
from tidy3d.components.base import cached_property
from tidy3d.components.data.data_array import IndexedDataArray
from tidy3d.components.transformation import ReflectionFromPlane, RotationAroundAxis
from tidy3d.components.types import TYPE_TAG_STR
from tidy3d.constants import MICROMETER, fp_eps
from tidy3d.exceptions import (
    AdjointError,
    SetupError,
    Tidy3dError,
    Tidy3dImportError,
    Tidy3dKeyError,
    ValidationError,
)
from tidy3d.log import log

from . import base
from .base.core import _TRANSLATION_PATH, at_core

if TYPE_CHECKING:
    from typing import Self

    from flexcompute.geometry.schema import GeometrySchema
    from gdstk import Cell
    from numpy.typing import DTypeLike, NDArray
    from pydantic import PositiveFloat

    from tidy3d.components.autograd import AutogradFieldMap
    from tidy3d.components.autograd.derivative_terms import ShapeDerivativeContext
    from tidy3d.components.autograd.types import GeometryAdjointSettings
    from tidy3d.components.types import (
        ArrayFloat1D,
        ArrayFloat2D,
        ArrayLike,
        Axis,
        Coordinate,
        PlanePosition,
    )
    from tidy3d.em.translate.sample_sets import SamplingContext, SurfaceSampleSet

# canonical adjoint sample-set keys; sidewall patches for 'vertices' (raw vertex
# winding) and 'sidewall_angle' (canonical CCW reference winding) are collected
# separately because the two paths deliberately use different polygon conventions
_POLYSLAB_SIDEWALL_KEY = ("sidewall_patches",)
_POLYSLAB_COPLANAR_SIDEWALL_KEY = ("coplanar_sidewall_patches",)
_POLYSLAB_SIDEWALL_ANGLE_KEY = ("sidewall_angle_patches",)
_POLYSLAB_SLAB_FACE = "slab_face"  # keys are ('slab_face', 0) and ('slab_face', 1)

# axial shift of the vertex reference plane per unit shift of ('slab_bounds', 0/1); with a
# nonzero sidewall angle, that shift also translates the tilted sidewalls along the axis
_REFERENCE_PLANE_SHIFT = {"bottom": (1.0, 0.0), "middle": (0.5, 0.5), "top": (0.0, 1.0)}

_MIN_POLYGON_AREA = fp_eps

_DILATION_EDGE_EVENTS = frozenset({FULLY_ERODED, DILATION_SELF_INTERSECTING, DILATION_HEALED})


def leggauss(n: int, dtype: DTypeLike) -> tuple[NDArray, NDArray]:
    """Cached Gauss-Legendre nodes and weights, cast to ``dtype``."""
    return _leggauss_cached(n, np.dtype(dtype))


@lru_cache(maxsize=128)
def _leggauss_cached(n: int, dtype: np.dtype) -> tuple[NDArray, NDArray]:
    g, w = _leggauss(n)
    return g.astype(dtype, copy=False), w.astype(dtype, copy=False)


def _arc_points_and_bulge_velocity(
    arc_start: ArrayFloat1D,
    arc_end: ArrayFloat1D,
    bulge: float,
    parameters: ArrayFloat1D,
) -> tuple[ArrayFloat2D, ArrayFloat2D, ArrayFloat2D, ArrayFloat2D]:
    """Return arc points, their full ``dpoint/dbulge``, tangents, and right normals."""
    chord = np.asarray(arc_end) - np.asarray(arc_start)
    chord_length = np.linalg.norm(chord)
    tangent = chord / chord_length
    right_normal = np.array([tangent[1], -tangent[0]])
    parameters = np.asarray(parameters)

    if np.isclose(bulge, 0):
        points = np.asarray(arc_start) + parameters[:, None] * chord
        normal_velocity = 2.0 * chord_length * parameters * (1.0 - parameters)
        tangents = np.broadcast_to(tangent, points.shape)
        normals = np.broadcast_to(right_normal, points.shape)
        return points, normal_velocity[:, None] * normals, tangents, normals

    half_chord = chord_length / 2.0
    midpoint = (np.asarray(arc_start) + np.asarray(arc_end)) / 2.0
    alpha = 2.0 * np.arctan(bulge) * (2.0 * parameters - 1.0)
    sin_half = np.sin(alpha / 2.0)
    cos_half = np.cos(alpha / 2.0)
    sin_half_over_bulge = sin_half / bulge
    bulge_factor = 1.0 + bulge**2
    tangent_offset = half_chord * bulge_factor * sin_half_over_bulge * cos_half
    normal_offset = half_chord * bulge * (1.0 - bulge_factor * sin_half_over_bulge**2)
    points = midpoint + tangent_offset[:, None] * tangent + normal_offset[:, None] * right_normal
    sin_alpha = np.sin(alpha)
    cos_alpha = np.cos(alpha)
    tangents = cos_alpha[:, None] * tangent - sin_alpha[:, None] * right_normal
    normals = sin_alpha[:, None] * tangent + cos_alpha[:, None] * right_normal
    # V_n = h/2 * ((1 + 1/b**2) cos(alpha) + 1 - 1/b**2).
    # Half-angle identities remove cancellation of the 1/b**2 terms.
    normal_velocity = half_chord * (cos_half**2 - sin_half_over_bulge**2)
    q = 2.0 * parameters.astype(float) - 1.0
    if abs(bulge) < 1e-3:
        # The direct tangent formula subtracts O(1/b) terms to get O(b).
        # This cubic expansion has O(h*b**5) absolute error (<1e-15*h here).
        tangent_velocity = half_chord * (
            2.0 / 3.0 * (q**3 - q) * bulge + 2.0 / 15.0 * (q - q**5) * bulge**3
        )
    else:
        half_angle = np.arctan(float(bulge)) * q
        tangent_velocity = (
            half_chord
            / bulge
            * (q - (1.0 + float(bulge) ** 2) * np.sin(half_angle) / bulge * np.cos(half_angle))
        )
    tangent_velocity = tangent_velocity.astype(points.dtype, copy=False)
    velocity = normal_velocity[:, None] * normals + tangent_velocity[:, None] * tangents
    return points, velocity, tangents, normals


class PolySlab(base.Planar):
    """Polygon extruded with optional sidewall angle along axis direction.

    Polygon edges may optionally be circular arcs via the ``bulges`` parameter, which
    follows the convention: ``bulge = tan(θ/4)`` where ``θ`` is the
    included angle of the arc. For CCW polygon, a positive bulge produces an arc that bulges outward
    ; a negative bulge bulges inward; and zero means a straight edge.

    Example
    -------
    >>> vertices = np.array([(0,0), (1,0), (1,1)])
    >>> p = PolySlab(vertices=vertices, axis=2, slab_bounds=(-1, 1))
    >>> # With arc segments (a rounded edge from vertex 1 to vertex 2):
    >>> p_arc = PolySlab(
    ...     vertices=vertices, axis=2, slab_bounds=(-1, 1), bulges=[0, 0.5, 0]
    ... )
    """

    _traced_supported_paths: ClassVar[tuple[PathType, ...]] = traced_paths(
        "vertices",
        "bulges",
        "sidewall_angle",
        ("slab_bounds", 0),
        ("slab_bounds", 1),
    )

    slab_bounds: tuple[TracedFloat, TracedFloat] = Field(
        title="Slab Bounds",
        description="Minimum and maximum positions of the slab along axis dimension.",
        json_schema_extra={"units": MICROMETER},
    )

    dilation: float = Field(
        default=0.0,
        title="Dilation",
        description="Dilation of the supplied polygon by shifting each edge along its "
        "normal outwards direction by a distance; a negative value corresponds to erosion.",
        json_schema_extra={"units": MICROMETER},
    )

    vertices: TracedArrayFloat2D = Field(
        title="Vertices",
        description="List of (d1, d2) defining the 2 dimensional positions of the polygon "
        "face vertices at the ``reference_plane``. "
        "The index of dimension should be in the ascending order: e.g. if "
        "the slab normal axis is ``axis=y``, the coordinate of the vertices will be in (x, z)",
        json_schema_extra={"units": MICROMETER},
    )

    bulges: TracedArrayFloat1D | None = Field(
        default=None,
        title="Bulges In Segments",
        description="List of values describing the bulge of each edge, following the typical convention: "
        "``bulge = tan(θ/4)`` where θ is the included angle of the arc. "
        "When ``bulges=None``, all segments are straight lines; otherwise, the number of bulge values "
        "must equal the number of vertices. ``bulges[i]`` defines the arc on the edge from vertex ``i`` "
        "to vertex ``(i+1) mod N``. "
        "Sign convention: ``bulge=0`` means straight line; ``bulge>0`` bulges outward "
        "(for CCW polygons); ``bulge<0`` bulges inward. "
        "All values must be finite. "
        "Canonicalization: bulges are kept synchronized with vertices during internal canonicalization. "
        "When winding order is reversed to CCW (i.e., when the input polygon is CW), bulges are permuted to match the reversed edges and "
        "their signs are flipped. When duplicate adjacent vertices are removed, the corresponding "
        "zero-bulge entry is dropped; a zero-length edge with non-zero bulge raises ``SetupError``.",
    )

    @staticmethod
    def make_shapely_polygon(vertices: ArrayLike) -> shapely.Polygon:
        """Make a shapely polygon from some vertices, first ensures they are untraced."""
        vertices = get_static(vertices)
        return shapely.Polygon(vertices)

    @model_validator(mode="after")
    def _validate_traced_bulge_limits(self) -> Self:
        """Traced zero bulges must obey the same limits as nonzero arcs."""
        if not hasbox(self.bulges):
            return self
        if hasbox(self.sidewall_angle) or not self._has_vertical_sidewall:
            self._raise_validation_error_at_loc(
                SetupError(
                    "Bulges are traced in the polygon. 'sidewall_angle' must be 0 "
                    "and cannot be traced by autograd."
                ),
                "sidewall_angle",
            )
        if not math.isclose(self.dilation, 0):
            self._raise_validation_error_at_loc(
                SetupError("Bulges are traced in the polygon. 'dilation' value must be 0."),
                "dilation",
            )
        return self

    @classmethod
    def from_gds(
        cls,
        gds_cell: Cell,
        axis: Axis,
        slab_bounds: tuple[float, float],
        gds_layer: int,
        gds_dtype: int | None = None,
        gds_scale: PositiveFloat = 1.0,
        dilation: float = 0.0,
        sidewall_angle: float = 0,
        reference_plane: PlanePosition = "middle",
    ) -> list[PolySlab]:
        """Import :class:`PolySlab` from a ``gdstk.Cell``.

        Merging must leave polygonal area without holes; otherwise :class:`.SetupError`
        is raised. For layouts with holes, see :meth:`.Geometry.from_gds`.

        Parameters
        ----------
        gds_cell : gdstk.Cell
            ``gdstk.Cell`` containing 2D geometric data.
        axis : int
            Integer index into the polygon's slab axis. (0,1,2) -> (x,y,z).
        slab_bounds: tuple[float, float]
            Minimum and maximum positions of the slab along ``axis``.
        gds_layer : int
            Layer index in the ``gds_cell``.
        gds_dtype : int = None
            Data-type index in the ``gds_cell``.
            If ``None``, imports all data for this layer into the returned list.
        gds_scale : float = 1.0
            Length scale used in GDS file in units of MICROMETER.
            For example, if gds file uses nanometers, set ``gds_scale=1e-3``.
            Must be positive.
        dilation : float = 0.0
            Dilation of the polygon in the base by shifting each edge along its
            normal outwards direction by a distance;
            a negative value corresponds to erosion.
        sidewall_angle : float = 0
            Angle of the sidewall.
            ``sidewall_angle=0`` (default) specifies vertical wall,
            while ``0<sidewall_angle<np.pi/2`` for the base to be larger than the top.
        reference_plane : PlanePosition = "middle"
            The position of the GDS layer. It can be at the ``bottom``, ``middle``,
            or ``top`` of the PolySlab. E.g. if ``axis=1``, ``bottom`` refers to the
            negative side of y-axis, and ``top`` refers to the positive side of y-axis.

        Returns
        -------
        list[:class:`PolySlab`]
            List of :class:`PolySlab` objects sharing ``axis`` and  slab bound properties.
        """

        from tidy3d.em.translate.geometry import polyslab_record_fields

        records = PolySlab._records_from_gds(
            gds_cell,
            axis,
            slab_bounds,
            gds_layer,
            gds_dtype,
            gds_scale,
            dilation,
            sidewall_angle,
            reference_plane,
            divide=False,
        )
        return [cls(**polyslab_record_fields(record)) for record in records]

    @staticmethod
    def _records_from_gds(
        gds_cell: Cell,
        axis: Axis,
        slab_bounds: tuple[float, float],
        gds_layer: int,
        gds_dtype: int | None,
        gds_scale: PositiveFloat,
        dilation: float,
        sidewall_angle: float,
        reference_plane: PlanePosition,
        *,
        divide: bool,
    ) -> list[GeometrySchema]:
        """Core PolySlab records of the merged polygon exteriors of a ``gdstk.Cell``; with
        ``divide``, each divides into simple slabs as a ComplexPolySlab does.

        Raises
        ------
        SetupError
            If merging leaves no polygonal area or creates holes.
        pydantic.ValidationError
            At the field of a dividing slab that breaks a rule, as building the slab does.
        """
        import gdstk

        gds_cell_class_name = str(gds_cell.__class__)
        if not isinstance(gds_cell, gdstk.Cell):
            if (
                "gdstk" in gds_cell_class_name
            ):  # Check if it might be a gdstk cell but gdstk is not found
                raise Tidy3dImportError(
                    "Module 'gdstk' not found. It is required to import gdstk cells."
                )
            raise ValueError(
                f"validate 'gds_cell' of type '{gds_cell_class_name}' "
                "does not seem to be associated with 'gdstk' package "
                "and therefore can't be loaded by Tidy3D."
            )
        failure: type[Tidy3dError] = SetupError
        rule_error: SlabRuleError | None = None
        with log as consolidated_logger, warnings_to(consolidated_logger.warning):
            try:
                return core_gds.polyslabs_from_gds(
                    gds_cell,
                    axis,
                    slab_bounds,
                    gds_layer,
                    gds_dtype,
                    gds_scale,
                    dilation,
                    sidewall_angle,
                    reference_plane,
                    divide=divide,
                )
            except core_gds.MissingLayerError as error:
                failure, message = Tidy3dKeyError, str(error)
            except SlabRuleError as error:
                rule_error, message = error, str(error)
            except core_gds.GdsImportError as error:
                message = str(error)
        # built after the block: a Tidy3D error logs itself when built, and inside the block the
        # log emits only its first message, so an earlier warning would hide this one
        if rule_error is not None:
            from tidy3d.em.translate.geometry import from_core

            # Tidy3D's own slab raises at the field that breaks the rule, as an upright slab does
            from_core(rule_error.record)
        raise failure(message)

    @property
    def center_axis(self) -> float:
        """Gets the position of the center of the geometry in the out of plane dimension."""
        return self._core.center_axis

    @property
    def length_axis(self) -> float:
        """Gets the length of the geometry along the out of plane dimension."""
        return self._core.length_axis

    @property
    def finite_length_axis(self) -> float:
        """Gets the length of the PolySlab along the out of plane dimension.
        First clips the slab bounds to LARGE_NUMBER and then returns difference.
        """
        return self._core.finite_length_axis

    @cached_property
    def reference_polygon(self) -> NDArray:
        """The polygon at the reference plane.

        Returns
        -------
        ArrayLike[float, float]
            The vertices of the polygon at the reference plane.
        """
        return self._core.reference_polygon

    @cached_property
    def middle_polygon(self) -> NDArray:
        """The polygon at the middle.

        Returns
        -------
        ArrayLike[float, float]
            The vertices of the polygon at the middle.
        """
        return self._core.middle_polygon

    @cached_property
    def base_polygon(self) -> NDArray:
        """The polygon at the base, derived from the ``middle_polygon``.

        Returns
        -------
        ArrayLike[float, float]
            The vertices of the polygon at the base.
        """
        return self._core.base_polygon

    @cached_property
    def top_polygon(self) -> NDArray:
        """The polygon at the top, derived from the ``middle_polygon``.

        Returns
        -------
        ArrayLike[float, float]
            The vertices of the polygon at the top.
        """
        return self._core.top_polygon

    @cached_property
    def _normal_2dmaterial(self) -> Axis:
        """Get the normal to the given geometry, checking that it is a 2D geometry."""
        if self.slab_bounds[0] != self.slab_bounds[1]:
            raise ValidationError("'Medium2D' requires the 'PolySlab' bounds to be equal.")
        return self.axis

    def _update_from_bounds(self, bounds: tuple[float, float], axis: Axis) -> PolySlab:
        """Returns an updated geometry which has been transformed to fit within ``bounds``
        along the ``axis`` direction."""
        if axis != self.axis:
            raise ValueError(
                f"'_update_from_bounds' may only be applied along axis '{self.axis}', "
                f"but was given axis '{axis}'."
            )
        return self.updated_copy(slab_bounds=tuple(bounds))

    @cached_property
    def _canonical_vertices_and_bulges(self) -> tuple[ArrayFloat2D, ArrayFloat1D]:
        """Canonical (CCW, deduplicated) vertices and bulges as a synchronized pair."""
        return self._core.canonical_vertices_and_bulges

    @property
    def _bulges(self) -> ArrayFloat1D:
        """Postprocessed bulge values."""
        return self._canonical_vertices_and_bulges[1]

    @cached_property
    def _has_vertical_sidewall(self) -> bool:
        """Whether the sidewall angle is exactly zero, judged on its static value."""
        return self._core.is_vertical

    @cached_property
    def _has_arc_segments(self) -> bool:
        """Whether this PolySlab has any non-zero bulge (arc) segments."""
        return self._core.has_arc_segments

    @cached_property
    def _discretized_reference_polygon(self) -> ArrayFloat2D:
        """Reference polygon with arc segments discretized to polylines.

        For polygons without arc segments, returns the regular reference_polygon.
        For polygons with arcs, returns a higher-resolution polyline approximation.
        """
        return self._core.discretized_reference_polygon

    @cached_property
    def is_ccw(self) -> bool:
        """Is this ``PolySlab`` CCW-oriented?"""
        return polygons.area(self.vertices) > 0

    @staticmethod
    def array_to_vertices(arr_vertices: NDArray) -> ArrayFloat2D:
        """Converts a numpy array of vertices to a list of tuples."""
        return list(arr_vertices)

    @staticmethod
    def vertices_to_array(vertices_tuple: ArrayFloat2D) -> NDArray:
        """Converts a list of tuples (vertices) to a numpy array."""
        return np.array(vertices_tuple)

    @cached_property
    def interior_angle(self) -> ArrayFloat1D:
        """Angle formed inside polygon by two adjacent edges."""

        if self._has_arc_segments:
            raise NotImplementedError(
                "interior_angle does not account for arc segment geometry. "
                "The angle at each vertex depends on the arc tangent directions, "
                "not the chord directions."
            )

        return polygons.interior_angles(self.reference_polygon)

    """ Autograd code """

    def _resolve_autograd_route(self, field_path: tuple[Any, ...]) -> None:
        """Resolve and validate one traced PolySlab path for adjoint routing."""
        if field_path == ("bulges",):
            if self.bulges is None:
                raise AdjointError(
                    "'PolySlab.bulges' derivatives require an explicit bulges array."
                )
            if (
                hasbox(self.sidewall_angle)
                or not self._has_vertical_sidewall
                or not math.isclose(self.dilation, 0)
            ):
                raise AdjointError(
                    "'PolySlab.bulges' derivatives require 'sidewall_angle=0' and 'dilation=0', "
                    "including when all bulge values are zero."
                )
        if self._has_arc_segments and field_path[0] not in ("vertices", "bulges", "slab_bounds"):
            parameter = "placement" if field_path == _TRANSLATION_PATH else f"path {field_path!r}"
            raise AdjointError(
                f"Automatic differentiation with respect to PolySlab {parameter} is not "
                "supported when vertices include non-zero bulge values. Only 'vertices', "
                "'bulges', and 'slab_bounds' are supported for arc-containing PolySlabs."
            )
        return super()._resolve_autograd_route(field_path)

    @staticmethod
    def _canonical_key_for_path(path: PathType) -> PathType | None:
        """Canonical sample-set key serving the given derivative path, if any."""
        if path in (("vertices",), ("bulges",)):
            return _POLYSLAB_SIDEWALL_KEY
        if path == ("sidewall_angle",):
            return _POLYSLAB_SIDEWALL_ANGLE_KEY
        if path[0] == "slab_bounds":
            return (_POLYSLAB_SLAB_FACE, path[1])
        return None

    def _make_adjoint_sample_sets(
        self, paths: list[PathType], ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> dict[PathType, SurfaceSampleSet]:
        """Generate the sidewall and slab-face sample sets for the requested paths.

        Every requested path's canonical key is present in the result; an explicit
        empty sample set under a key means that surface legitimately contributes no
        samples (zero gradient), e.g. for faces outside the simulation domain or a
        slab fully outside it.
        """
        from tidy3d.em.translate.sample_sets import (
            SurfaceSampleSet,
        )

        intersect_min, intersect_max = map(np.asarray, ctx.bounds_intersect)
        sim_min, sim_max = map(np.asarray, ctx.simulation_bounds)

        extents = intersect_max - intersect_min
        is_2d = np.isclose(extents[self.axis], 0.0)

        path_by_key = {}
        if _TRANSLATION_PATH in paths:
            path_by_key[_POLYSLAB_SIDEWALL_KEY] = _TRANSLATION_PATH
            path_by_key[(_POLYSLAB_SLAB_FACE, 0)] = _TRANSLATION_PATH
            path_by_key[(_POLYSLAB_SLAB_FACE, 1)] = _TRANSLATION_PATH
        for path in paths:
            key = self._canonical_key_for_path(path)
            if key == _POLYSLAB_SIDEWALL_ANGLE_KEY and not is_2d:
                # the angle reads the sidewall set's forces: one set per wall, so a PEC collar
                # does not split its traction, and a slice through the slab axis shares the
                # sidewall's planar sampling
                path_by_key.setdefault(_POLYSLAB_SIDEWALL_KEY, path)
                continue
            if key is not None:
                path_by_key[key] = path
            if key is not None and key[0] == _POLYSLAB_SLAB_FACE and self._sidewall_shift(key[1]):
                path_by_key.setdefault(_POLYSLAB_SIDEWALL_KEY, path)

        # early return if polyslab is not in simulation domain
        slab_min, slab_max = self.slab_bounds
        if (slab_max < sim_min[self.axis]) or (slab_min > sim_max[self.axis]):
            log.warning(
                "'PolySlab' lies completely outside the simulation domain.",
                log_once=True,
            )
            return {key: SurfaceSampleSet.empty() for key in path_by_key}

        surrogate = self._bulge_surrogate(settings, differentiate_bulges=("bulges",) in paths)
        sampler = self if surrogate is None else surrogate[0]
        sample_sets = {}
        # Canonical order keeps equivalent geometry parameterizations' sampling
        # clouds identical, independent of derivative-path order.
        for key in sorted(path_by_key, key=str):
            if key == _POLYSLAB_SIDEWALL_KEY:
                if ("vertices",) in paths or ("bulges",) in paths:
                    vertices = sampler._vertex_gradient_reference_polygon
                else:
                    vertices = sampler.reference_polygon
                    if not sampler.is_ccw:
                        vertices = vertices[::-1]
                sample_sets.update(
                    sampler._make_sidewall_sample_sets(
                        sim_min=sim_min,
                        sim_max=sim_max,
                        is_2d=is_2d,
                        dx=ctx.spacing,
                        settings=settings,
                        vertices=vertices,
                    )
                )
                continue
            elif key == _POLYSLAB_SIDEWALL_ANGLE_KEY:
                # 2D sim => no dependence on theta (z_local=0)
                sample_set = None
            else:  # slab face
                idx = key[1]
                face_coord = self.slab_bounds[idx]

                # face entirely outside -> no samples (gradient 0)
                if (
                    np.isinf(face_coord)
                    or face_coord < sim_min[self.axis]
                    or face_coord > sim_max[self.axis]
                    or is_2d
                ):
                    sample_set = None
                else:
                    sample_set = sampler._make_slab_face_sample_set(
                        min_max_index=idx, ctx=ctx, settings=settings
                    )

            sample_sets[key] = sample_set if sample_set is not None else SurfaceSampleSet.empty()

        return sample_sets

    def _compute_derivatives_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
    ) -> AutogradFieldMap:
        """Compute geometry-parameter derivatives from sample sets."""
        vjps: AutogradFieldMap = {}
        if _TRANSLATION_PATH in paths:
            required_keys = {
                _POLYSLAB_SIDEWALL_KEY,
                (_POLYSLAB_SLAB_FACE, 0),
                (_POLYSLAB_SLAB_FACE, 1),
            }
            missing = required_keys.difference(sample_sets)
            if missing:
                raise AdjointError(
                    "'PolySlab' sample sets are missing translation keys "
                    f"{tuple(sorted(missing, key=str))}; got keys {tuple(sample_sets)}."
                )

            translation = np.zeros(3)
            # Rigid translation uses the full outward normal, including the
            # extrusion-axis component of slanted sidewalls.
            for key in required_keys | {_POLYSLAB_COPLANAR_SIDEWALL_KEY}:
                sample_set = sample_sets.get(key)
                if sample_set is not None and sample_set.num_points:
                    translation += np.sum(self._sample_set_forces(derivative_info, key), axis=0)
            vjps[_TRANSLATION_PATH] = tuple(translation.tolist())

        vertex_grad = None
        surrogate = None
        for path in paths:
            key = self._canonical_key_for_path(path)
            if key is None:
                continue
            if key == _POLYSLAB_SIDEWALL_ANGLE_KEY and key not in sample_sets:
                key = _POLYSLAB_SIDEWALL_KEY  # staged without its own set
            if key not in sample_sets:
                raise AdjointError(
                    f"'PolySlab' sample sets are missing the canonical {key} key needed for "
                    f"derivative path {path}; got keys {tuple(sample_sets)}."
                )
            sample_set = sample_sets[key]

            if path in (("vertices",), ("bulges",)):
                if vertex_grad is None:
                    surrogate = self._bulge_surrogate(
                        derivative_info.settings, differentiate_bulges=("bulges",) in paths
                    )
                    sampler = self if surrogate is None else surrogate[0]
                    vertex_grad = np.zeros_like(sampler.vertices, dtype=float)
                    for sidewall_key in (_POLYSLAB_SIDEWALL_KEY, _POLYSLAB_COPLANAR_SIDEWALL_KEY):
                        sidewall = sample_sets.get(sidewall_key)
                        if sidewall is not None and sidewall.num_points:
                            vertex_grad += sampler._vertices_vjp_from_sample_set(
                                sidewall, derivative_info, sidewall_key
                            )
                vjps[path] = (
                    vertex_grad
                    if surrogate is None
                    else self._bulge_pullback(path, vertex_grad, surrogate[1])
                )
            elif path == ("sidewall_angle",):
                angle_keys = (key,)
                if key == _POLYSLAB_SIDEWALL_KEY:
                    angle_keys = (key, _POLYSLAB_COPLANAR_SIDEWALL_KEY)
                v = 0.0
                for angle_key in angle_keys:
                    angle_set = sample_sets.get(angle_key)
                    if angle_set is not None and angle_set.num_points:
                        forces = self._sample_set_forces(derivative_info, angle_key)
                        velocity = self._sidewall_angle_velocity(angle_set)
                        v += float(np.sum(np.einsum("ij,ij->i", forces, velocity)))
                vjps[path] = v
            else:  # slab_bounds
                # raising either slab bound moves its face along +axis
                v = 0.0
                if sample_set.num_points > 0:
                    forces = self._sample_set_forces(derivative_info, key)
                    v = float(np.sum(forces[:, self.axis]))
                shift = self._sidewall_shift(path[1])
                if shift:
                    v += shift * self._sidewall_axial_vjp(sample_sets, derivative_info)
                vjps[path] = v

        return vjps

    def _adjoint_sampling_geometry(self, settings: GeometryAdjointSettings) -> Self:
        """Use the sampled arc polyline for adjoint Boolean containment checks."""
        if not self._has_arc_segments:
            return self
        surrogate = self._bulge_surrogate(settings)
        return self if surrogate is None else surrogate[0]

    def _bulge_surrogate(
        self, settings: GeometryAdjointSettings, *, differentiate_bulges: bool = True
    ) -> tuple[Self, dict[str, NDArray]] | None:
        """Straight ``PolySlab`` through points on every edge, used for adjoint sampling.

        Curved edges get points at uniform arc parameters. Straight edges are
        subdivided only for ``bulges`` derivatives, which need interior vertices
        to capture deformation at zero bulge. The pullback is exact for the
        polyline, which approximates arcs with relative gradient error ~1/N**2.
        ``None`` without an explicit bulges array, for slanted or dilated slabs,
        or when all edges are straight and no bulge derivative is requested.
        """
        if (
            self.bulges is None
            or not self._has_vertical_sidewall
            or not math.isclose(self.dilation, 0)
        ):
            return None
        bulges = np.asarray(get_static(self.bulges), dtype=float)
        straight_edges = np.isclose(bulges, 0)
        if not differentiate_bulges and np.all(straight_edges):
            return None
        vertices = np.asarray(get_static(self.vertices), dtype=float)
        parts = []
        for edge, (start, end, bulge) in enumerate(
            zip(vertices, np.roll(vertices, -1, axis=0), bulges)
        ):
            half_chord = np.linalg.norm(end - start) / 2
            # Keep one point for zero-length or unoptimized straight edges.
            if half_chord == 0 or (straight_edges[edge] and not differentiate_bulges):
                parts.append((start[None], np.zeros((1, 2)), [[-1.0, 0.0]], [edge]))
                continue
            angle = 4 * math.atan(abs(bulge))
            num = max(
                settings.polyslab_bulge_min_segments,
                math.ceil(angle / polygons.ARC_ANGULAR_STEP),
            )
            s = np.arange(num) / num
            points, velocity, _, _ = _arc_points_and_bulge_velocity(start, end, bulge, s)
            tangent = (end - start) / (2 * half_chord)
            local = (points - (start + end) / 2) / half_chord
            offsets = np.stack((local @ tangent, local @ [tangent[1], -tangent[0]]), axis=1)
            parts.append((points, velocity, offsets, np.full(num, edge)))
        points, velocity, offsets, edges = (
            np.concatenate([np.asarray(part[i]) for part in parts]) for i in range(4)
        )
        surrogate = self.updated_copy(vertices=points, bulges=None)
        return surrogate, {
            "velocity": velocity,
            "offsets": offsets,
            "edges": edges.astype(int),
        }

    def _bulge_pullback(self, path: PathType, grad: NDArray, data: dict[str, NDArray]) -> NDArray:
        """Map surrogate vertex gradients to ``bulges`` or ``vertices`` gradients.

        A surrogate point is ``mid + c_t * (end - start) / 2 + c_n * R(end - start) / 2``
        with ``R(x, y) = (y, -x)``; ``c_t`` and ``c_n`` depend only on the bulge.
        """
        edges, num_vertices = data["edges"], len(get_static(self.vertices))
        if path == ("bulges",):
            weights = np.sum(grad * data["velocity"], axis=1)
            return np.bincount(edges, weights=weights, minlength=num_vertices)
        c_t, c_n = data["offsets"][:, :1], data["offsets"][:, 1:]
        rotated = np.stack((-grad[:, 1], grad[:, 0]), axis=1)
        to_start = 0.5 * ((1 - c_t) * grad - c_n * rotated)
        to_end = 0.5 * ((1 + c_t) * grad + c_n * rotated)
        ends = (edges + 1) % num_vertices
        return np.stack(
            [
                np.bincount(edges, weights=to_start[:, i], minlength=num_vertices)
                + np.bincount(ends, weights=to_end[:, i], minlength=num_vertices)
                for i in range(2)
            ],
            axis=1,
        )

    def _sidewall_shift(self, bound_index: int) -> float:
        """Axial sidewall shift per unit shift of ``slab_bounds[bound_index]``."""
        if self._has_vertical_sidewall:
            return 0.0
        return _REFERENCE_PLANE_SHIFT[self.reference_plane][bound_index]

    def _sidewall_axial_vjp(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        derivative_info: ShapeDerivativeContext,
    ) -> float:
        """VJP of a rigid axial translation of the sidewalls (velocity along the slab axis)."""
        if _POLYSLAB_SIDEWALL_KEY not in sample_sets:
            raise AdjointError(
                f"'PolySlab' sample sets are missing the canonical {_POLYSLAB_SIDEWALL_KEY} key "
                "needed for slab-bound derivatives with a nonzero sidewall angle; got keys "
                f"{tuple(sample_sets)}."
            )
        sample_set = sample_sets[_POLYSLAB_SIDEWALL_KEY]
        if sample_set.num_points == 0:
            return 0.0
        forces = self._sample_set_forces(derivative_info, _POLYSLAB_SIDEWALL_KEY)
        return float(np.sum(forces[:, self.axis]))

    def _vertices_vjp_from_sample_set(
        self,
        sample_set: SurfaceSampleSet,
        derivative_info: ShapeDerivativeContext,
        key: PathType,
    ) -> NDArray:
        """Evaluate the sidewall sample set and scatter to per-vertex gradients."""
        from tidy3d.em.translate.sample_sets import (
            PolySlabSidewallMetadata,
            typed_sample_set_metadata,
        )

        metadata = typed_sample_set_metadata(sample_set, PolySlabSidewallMetadata, "PolySlab")

        # per-sample force vectors, in-plane components
        forces = self._sample_set_forces(derivative_info, key)
        forces_2d = np.delete(forces, self.axis, axis=1)

        # a vertex displacement moves the adjacent sidewall patches horizontally with the
        # hat-function velocity (1 - s) at the edge start and s at its end; contract each
        # patch force with those velocities and scatter to the two vertices
        edge_idx = np.asarray(metadata.edge_indices.values).astype(int)
        s = np.asarray(metadata.s_vals.values)

        # Accumulate per-vertex contributions using bincount (O(N_patches))
        num_vertices = len(self.vertices)
        idx0 = edge_idx
        idx1 = (edge_idx + 1) % num_vertices

        def scatter(patch_forces: NDArray) -> NDArray:
            """Scatter in-plane patch forces ``(N, 2)`` to the vertices of their edges."""
            contrib0 = (1.0 - s)[:, None] * patch_forces
            contrib1 = s[:, None] * patch_forces
            v0x = np.bincount(idx0, weights=contrib0[:, 0], minlength=num_vertices)
            v0y = np.bincount(idx0, weights=contrib0[:, 1], minlength=num_vertices)
            v1x = np.bincount(idx1, weights=contrib1[:, 0], minlength=num_vertices)
            v1y = np.bincount(idx1, weights=contrib1[:, 1], minlength=num_vertices)
            return np.stack((v0x + v1x, v0y + v1y), axis=1)

        vjp_per_vertex = scatter(forces_2d)
        if not math.isclose(self.dilation, 0) or not self._has_vertical_sidewall:
            offsets = self.dilation - (
                sample_set.points.values[:, self.axis] - self._core.reference_axis_position
            ) * np.tan(self.sidewall_angle)
            # Offset vertices are v + distance * unit_shift(v). Accumulate the
            # distance-weighted forces before one pullback, including both dilation
            # and the sidewall offset at each height, rather than tracing every slice.
            offset_sign = 1.0 if self.is_ccw else -1.0
            shift_vjp, _ = make_vjp(lambda v: polygons.shift_vertices(v, offset_sign)[0] - v)(
                np.array(self.vertices)
            )
            vjp_per_vertex += shift_vjp(scatter(forces_2d * offsets[:, None]))
        return vjp_per_vertex

    def _sidewall_angle_velocity(self, sample_set: SurfaceSampleSet) -> NDArray:
        """Surface velocity vectors ``(N, 3)`` of the sidewall for a unit change of angle.

        The cross-section at height ``z`` is the reference polygon offset by
        ``d(z) = -(z - z_ref) tan(theta)``, so the sidewall moves horizontally along the
        in-plane outward normal at the rate ``dd/dtheta = -(z - z_ref) sec(theta)^2``.
        """
        points = np.asarray(sample_set.points.values)
        normals = np.asarray(sample_set.normals.values)
        in_plane = normals.copy()
        in_plane[:, self.axis] = 0.0
        in_plane = self.normalize_vect(in_plane)
        cos_theta = np.cos(get_static(self.sidewall_angle))
        z_local = points[:, self.axis] - self._core.reference_axis_position
        rate = -z_local / (cos_theta * cos_theta)
        return rate[:, None] * in_plane

    # ---- Shared helpers for VJP surface integrations ----
    def _z_slices(
        self, sim_min: NDArray, sim_max: NDArray, is_2d: bool, dx: float, dtype: DTypeLike
    ) -> tuple[NDArray, float, float, float]:
        """Compute z-slice centers and spacing within bounds.

        Returns (z_centers, dz, z0, z1). For 2D, returns single center and dz=1.
        """
        if is_2d:
            midpoint_z = np.maximum(
                np.minimum(self.center_axis, sim_max[self.axis]),
                sim_min[self.axis],
            )
            zc = np.array([midpoint_z], dtype=dtype)
            return zc, 1.0, self.center_axis, self.center_axis

        z0 = max(self.slab_bounds[0], sim_min[self.axis])
        z1 = min(self.slab_bounds[1], sim_max[self.axis])
        if z1 <= z0:
            return np.array([], dtype=dtype), 0.0, z0, z1

        n_z = max(1, int(np.ceil((z1 - z0) / dx)))
        dz = (z1 - z0) / n_z
        z_centers = np.linspace(z0 + dz / 2, z1 - dz / 2, n_z, dtype=dtype)
        return z_centers, dz, z0, z1

    @staticmethod
    def _clip_edges_to_bounds_batch(
        segment_starts: NDArray,
        segment_ends: NDArray,
        sim_min: NDArray,
        sim_max: NDArray,
        *,
        edge_clip_tolerance: float,
        dtype: DTypeLike,
    ) -> tuple[NDArray, NDArray, NDArray]:
        """
        Compute parametric bounds for multiple segments clipped to simulation bounds.

        Parameters
        ----------
        segment_starts : NDArray
            (N, 3) array of segment start coordinates.
        segment_ends : NDArray
            (N, 3) array of segment end coordinates.
        sim_min : NDArray
            (3,) array of simulation minimum bounds.
        sim_max : NDArray
            (3,) array of simulation maximum bounds.
        edge_clip_tolerance : float
            Padding tolerance applied when clipping against the bounds.
        dtype : DTypeLike
            Floating-point dtype of the returned parametric values.

        Returns
        -------
        is_within_bounds : NDArray
            (N,) boolean array indicating if the segment intersects the bounds.
        t_starts : NDArray
            (N,) array of parametric start values (0.0 to 1.0).
        t_ends : NDArray
            (N,) array of parametric end values (0.0 to 1.0).
        """
        n = segment_starts.shape[0]

        t_starts = np.zeros(n, dtype=dtype)
        t_ends = np.ones(n, dtype=dtype)
        is_within_bounds = np.ones(n, dtype=bool)

        for dim in range(3):
            start_coords = segment_starts[:, dim]
            end_coords = segment_ends[:, dim]
            bound_min = sim_min[dim]
            bound_max = sim_max[dim]

            # check for parallel edges (faster than isclose)
            parallel = np.abs(start_coords - end_coords) < 1e-12

            # parallel edges: check if outside bounds
            outside = parallel & (
                (start_coords < (bound_min - edge_clip_tolerance))
                | (start_coords > (bound_max + edge_clip_tolerance))
            )
            is_within_bounds &= ~outside

            # non-parallel edges: compute t_min, t_max
            not_parallel = ~parallel & is_within_bounds
            if np.any(not_parallel):
                denom = np.where(not_parallel, end_coords - start_coords, 1.0)  # avoid div by zero
                t_min = (bound_min - start_coords) / denom
                t_max = (bound_max - start_coords) / denom

                # swap if needed
                swap = t_min > t_max
                t_min_new = np.where(swap, t_max, t_min)
                t_max_new = np.where(swap, t_min, t_max)

                # update t_starts and t_ends for valid non-parallel edges
                t_starts = np.where(not_parallel, np.maximum(t_starts, t_min_new), t_starts)
                t_ends = np.where(not_parallel, np.minimum(t_ends, t_max_new), t_ends)

                # still valid?
                is_within_bounds &= ~not_parallel | (t_starts < t_ends)

        is_within_bounds &= t_ends > t_starts + edge_clip_tolerance

        return is_within_bounds, t_starts, t_ends

    @staticmethod
    def _adaptive_edge_samples(
        L: float,
        dx: float,
        t_start: float = 0.0,
        t_end: float = 1.0,
        *,
        quadrature_sample_fraction: float,
        gauss_quadrature_order: int,
        dtype: DTypeLike,
    ) -> tuple[NDArray, NDArray]:
        """
        Compute Gauss samples and weights along [t_start, t_end] with adaptive count.

        Parameters
        ----------
        L : float
            Physical length of the full edge.
        dx : float
            Target discretization step size.
        t_start : float, optional
            Start parameter, by default 0.0.
        t_end : float, optional
            End parameter, by default 1.0.
        quadrature_sample_fraction : float
            Fraction of the uniform sample count used as the Gauss point count.
        gauss_quadrature_order : int
            Local order of the composite Gauss rule.
        dtype : DTypeLike
            Floating-point dtype of the returned samples and weights.

        Returns
        -------
        tuple[NDArray, NDArray]
            Tuple of (samples, weights) for the integration.
        """
        L_eff = L * max(0.0, t_end - t_start)
        n_uniform = max(1, int(np.ceil(L_eff / dx)))
        n_gauss = (
            max(2, n_uniform)
            if n_uniform <= 3
            else max(2, int(n_uniform * quadrature_sample_fraction))
        )
        if n_gauss <= gauss_quadrature_order:
            g, w = leggauss(n_gauss, dtype)
            half_range = 0.5 * (t_end - t_start)
            s = (half_range * g + 0.5 * (t_end + t_start)).astype(dtype, copy=False)
            wt = (w * half_range).astype(dtype, copy=False)
            return s, wt

        # composite Gauss with fixed local order
        g_loc, w_loc = leggauss(gauss_quadrature_order, dtype)
        segs = max(1, int(np.ceil(n_gauss / gauss_quadrature_order)))
        edges_t = np.linspace(t_start, t_end, segs + 1, dtype=dtype)

        # compute all segments at once
        a = edges_t[:-1]  # (segs,)
        b = edges_t[1:]  # (segs,)
        half_width = 0.5 * (b - a)  # (segs,)
        mid = 0.5 * (b + a)  # (segs,)

        # (segs, 1) * (order,) + (segs, 1) -> (segs, order)
        S = (half_width[:, None] * g_loc + mid[:, None]).astype(dtype, copy=False)
        W = (half_width[:, None] * w_loc).astype(dtype, copy=False)
        return S.ravel(), W.ravel()

    def _collect_sidewall_patches(
        self,
        vertices: NDArray,
        next_v: NDArray,
        edges: NDArray,
        basis: dict,
        sim_min: NDArray,
        sim_max: NDArray,
        is_2d: bool,
        dx: float,
        settings: GeometryAdjointSettings,
        slice_axis: int | None = None,
    ) -> dict:
        """
        Collect sidewall patch geometry for batched VJP evaluation.

        Parameters
        ----------
        vertices : NDArray
            Array of polygon vertices.
        next_v : NDArray
            Array of next vertices (forming edges).
        edges : NDArray
            Edge vectors.
        basis : dict
            Basis vectors dictionary.
        sim_min : NDArray
            Simulation minimum bounds.
        sim_max : NDArray
            Simulation maximum bounds.
        is_2d : bool
            Whether the simulation is 2D.
        dx : float
            Discretization step.
        settings : GeometryAdjointSettings
            Adjoint settings for this pass (dtype, clip tolerance, quadrature).
        slice_axis : int | None
            Collapsed tangential axis for intersection-local sidewall quadrature.

        Returns
        -------
        dict
            Dictionary containing:
            - centers: (N, 3) array of patch centers.
            - normals: (N, 3) array of patch normals.
            - perps1: (N, 3) array of first tangent vectors.
            - perps2: (N, 3) array of second tangent vectors.
            - Ls: (N,) array of edge lengths.
            - s_vals: (N,) array of parametric coordinates along the edge.
            - s_weights: (N,) array of quadrature weights.
            - zc_vals: (N,) array of z-coordinates.
            - dz: float, slice thickness.
            - edge_indices: (N,) array of original edge indices.
        """
        _dtype = settings.gradient_dtype_float

        theta = get_static(self.sidewall_angle)
        z_ref = self._core.reference_axis_position

        cos_th = np.cos(theta)
        cos_th = np.clip(cos_th, 1e-12, 1.0)
        tan_th = np.tan(theta)
        dprime = -tan_th  # dd/dz

        # axis unit vector in 3D
        axis_vec = np.zeros(3, dtype=_dtype)
        axis_vec[self.axis] = 1.0

        # densify along axis as |theta| grows, dz scales with cos(theta)
        # Keep static geometry and clipping in double precision; only the emitted
        # samples and frames use the gradient dtype.
        z_centers, dz, _z0, _z1 = self._z_slices(
            sim_min, sim_max, is_2d=is_2d, dx=dx * cos_th, dtype=float
        )

        patches = {key: [] for key in ("centers", "Ls", "s_vals", "s_weights", "edge_indices")}
        frames = np.empty((3, len(vertices), 3), dtype=_dtype)
        line_edges = np.zeros(len(vertices), dtype=bool)

        def finish() -> dict:
            result = {}
            for key, batches in patches.items():
                dtype = int if key == "edge_indices" else _dtype
                result[key] = (
                    np.concatenate(batches).astype(dtype, copy=False)
                    if batches
                    else np.empty((0, 3) if key == "centers" else (0,), dtype=dtype)
                )
            result.update(
                {
                    key: np.take(frames[i], result["edge_indices"], axis=0)
                    for i, key in enumerate(("normals", "perps1", "perps2"))
                }
            )
            result["zc_vals"] = result["centers"][:, self.axis]
            result["is_line"] = line_edges[result["edge_indices"]]
            return {**result, "dz": dz}

        if not is_2d and len(z_centers) == 0:
            return finish()
        n_edges = len(vertices)
        denom_edge = max(dx * cos_th, 1e-12)

        # if the simulation is effectively 2D (one tangential dimension collapsed),
        # slightly expand degenerate bounds to enable finite-length clipping of edges.
        sim_min_eff = np.array(sim_min, dtype=float)
        sim_max_eff = np.array(sim_max, dtype=float)
        for dim in range(3):
            if dim == self.axis:
                continue
            if np.isclose(sim_max_eff[dim] - sim_min_eff[dim], 0.0):
                sim_min_eff[dim] -= 0.5 * dx
                sim_max_eff[dim] += 0.5 * dx

        # pre-compute values that are constant across z slices
        n_z = len(z_centers)
        z_centers_arr = np.asarray(z_centers, dtype=float)
        d_all = -(z_centers_arr - z_ref) * tan_th  # (n_z,)
        # shift_vertices() treats positive distances as outward offsets for CCW polygons.
        # Preserve the caller's vertex order, but flip the offset for CW inputs so the
        # physical sidewall slices match the outward normals used by the VJP integrand.
        offset_sign = 1.0 if polygons.area(get_static(vertices)) > 0 else -1.0
        slice_vertices = np.asarray(
            [polygons.shift_vertices(vertices, offset_sign * dist)[0] for dist in d_all],
            dtype=float,
        )
        slice_next_vertices = np.roll(slice_vertices, -1, axis=1)

        plane_axes = [i for i in range(3) if i != self.axis]
        if slice_axis is not None:
            end_offsets = -(np.asarray((_z0, _z1)) - z_ref) * tan_th
            # Shallow taper amplifies coordinate rounding into intersection-position error.
            end_vertices = np.asarray(
                [polygons.shift_vertices(vertices, offset_sign * dist)[0] for dist in end_offsets],
                dtype=float,
            )

        def append_samples(
            xyz: NDArray,
            s_list: NDArray,
            w_list: NDArray,
            L_slice: float,
            edge_index: int,
        ) -> None:
            """Store line and surface samples using the same field layout."""
            count = len(s_list)
            patches["centers"].append(xyz)
            patches["Ls"].append(np.full(count, L_slice, dtype=_dtype))
            patches["s_vals"].append(s_list)
            patches["s_weights"].append(np.asarray(w_list, dtype=_dtype))
            patches["edge_indices"].append(np.full(count, edge_index, dtype=int))

        # slanted local basis (constant across z for non-slanted case)
        # for slanted: rz = axis_vec + dprime * n2d, but dprime is constant
        for ei, (v0, v1) in enumerate(zip(vertices, next_v)):
            edge_vec = v1 - v0
            L = np.sqrt(np.dot(edge_vec, edge_vec))
            if L < 1e-12:
                continue

            # constant along edge: unit tangent in 3D (no axis component)
            t_edge = basis["perp1"][ei]

            # outward in-plane normal from canonical basis normal
            n2d = basis["norm"][ei].copy()
            n2d[self.axis] = 0.0
            nrm = np.linalg.norm(n2d)
            if not np.isclose(nrm, 0.0):
                n2d = n2d / nrm
            else:
                # fallback to right-handed construction if degenerate
                tmp = np.cross(axis_vec, t_edge)
                n2d = tmp / (np.linalg.norm(tmp) + 1e-20)

            # compute basis vectors once per edge
            rz = axis_vec + dprime * n2d
            T1_vec = t_edge
            N_vec = np.cross(T1_vec, rz)
            N_norm = np.linalg.norm(N_vec)
            if not np.isclose(N_norm, 0.0):
                N_vec = N_vec / N_norm

            # align N with outward edge normal
            if float(np.dot(N_vec, basis["norm"][ei])) < 0.0:
                N_vec = -N_vec

            T2_vec = np.cross(N_vec, T1_vec)
            T2_norm = np.linalg.norm(T2_vec)
            if not np.isclose(T2_norm, 0.0):
                T2_vec = T2_vec / T2_norm

            frames[:, ei] = (N_vec, T1_vec, T2_vec)

            if slice_axis is not None:
                projection = np.linalg.norm(np.delete(N_vec, slice_axis))
                # Treat roundoff-sized tilts as parallel, but retain shallow intersections.
                if projection > np.finfo(float).eps:
                    wall = np.empty((4, 3), dtype=float)
                    wall[:, self.axis] = (_z0, _z0, _z1, _z1)
                    next_ei = (ei + 1) % n_edges
                    wall[:, plane_axes] = (
                        end_vertices[0, ei],
                        end_vertices[0, next_ei],
                        end_vertices[1, next_ei],
                        end_vertices[1, ei],
                    )
                    slice_samples = self._sample_sidewall_slice(
                        wall, slice_axis, sim_min, sim_max, dx, settings
                    )
                    if slice_samples is None:
                        continue
                    xyz, s, weights, length = slice_samples
                    line_edges[ei] = True
                    # Cancel the surface-thickness factor used by the shared area
                    # calculation; the projected normal supplies the line pullback.
                    append_samples(xyz, s, weights * cos_th / (dz * projection), length, ei)
                    continue
                # Coplanar walls keep the existing finite-area strip sampling.

            # batch compute true offset-polygon segment starts and ends for all z slices
            # rather than translating the reference edge, which over-samples near vertices
            # when the cross-section shrinks.
            segment_vertices = slice_vertices[:, ei, :]
            segment_next_vertices = slice_next_vertices[:, ei, :]
            segment_edges = segment_next_vertices - segment_vertices
            segment_lengths = np.linalg.norm(segment_edges, axis=1)

            segment_starts = np.empty((n_z, 3), dtype=float)
            segment_ends = np.empty((n_z, 3), dtype=float)
            segment_starts[:, self.axis] = z_centers_arr
            segment_starts[:, plane_axes] = segment_vertices
            segment_ends[:, self.axis] = z_centers_arr
            segment_ends[:, plane_axes] = segment_next_vertices

            # batch clip all z slices at once
            is_within_bounds, t_starts, t_ends = self._clip_edges_to_bounds_batch(
                segment_starts,
                segment_ends,
                sim_min_eff,
                sim_max_eff,
                edge_clip_tolerance=settings.edge_clip_tolerance,
                dtype=_dtype,
            )

            # process only valid z slices (sampling has variable output sizes)
            valid_indices = np.nonzero(is_within_bounds)[0]
            if len(valid_indices) == 0:
                continue

            # group z slices by unique (t0, t1) pairs to avoid redundant quadrature calculations.
            # since most z-slices will have identical clipping bounds (0.0, 1.0),
            # we can compute the Gauss samples once and reuse them for almost all slices.
            # rounding ensures we get cache hits despite tiny floating point differences.
            t0_valid = np.round(t_starts[valid_indices], 10)
            t1_valid = np.round(t_ends[valid_indices], 10)

            # simple cache for sampling results: (t0, t1) -> (s_list, w_list)
            sample_cache = {}

            # process each z slice
            for zi, t0, t1 in zip(valid_indices, t0_valid, t1_valid):
                L_slice = segment_lengths[zi]
                if L_slice < 1e-12:
                    continue

                sample_cache_key = (t0, t1, np.round(L_slice, 10))
                if sample_cache_key not in sample_cache:
                    sample_cache[sample_cache_key] = self._adaptive_edge_samples(
                        L_slice,
                        denom_edge,
                        t0,
                        t1,
                        quadrature_sample_fraction=settings.quadrature_sample_fraction,
                        gauss_quadrature_order=settings.gauss_quadrature_order,
                        dtype=_dtype,
                    )

                s_list, w_list = sample_cache[sample_cache_key]
                if len(s_list) == 0:
                    continue

                zc = z_centers_arr[zi]
                segment_v0 = segment_vertices[zi]
                segment_edge = segment_edges[zi]

                pts2d = segment_v0 + s_list[:, None] * segment_edge  # faster than np.outer

                # inline unpop_axis_vect for xyz computation
                n_pts = len(s_list)
                xyz = np.empty((n_pts, 3), dtype=_dtype)
                xyz[:, self.axis] = zc
                xyz[:, plane_axes] = pts2d

                append_samples(xyz, s_list, w_list, L_slice, ei)

        return finish()

    def _sample_sidewall_slice(
        self,
        wall: NDArray,
        slice_axis: int,
        sim_min: NDArray,
        sim_max: NDArray,
        dx: float,
        settings: GeometryAdjointSettings,
    ) -> tuple[NDArray, NDArray, NDArray, float] | None:
        """Sample a ruled wall's actual plane intersection, preserving vertex scatter positions."""
        tol = settings.edge_clip_tolerance
        next_wall = np.roll(wall, -1, axis=0)
        distances = wall[:, slice_axis] - sim_min[slice_axis]
        next_distances = np.roll(distances, -1)
        # Half-open crossings take the positive-side limit at shared vertices.
        # At tangent tips the derivative is one-sided, and both walls can contribute.
        # Do not snap signs using the clipping tolerance: shallow walls still intersect.
        crosses = (distances > 0) != (next_distances > 0)
        if np.count_nonzero(crosses) < 2:
            return None
        fractions = distances[crosses] / (distances[crosses] - next_distances[crosses])
        points = wall[crosses] + fractions[:, None] * (next_wall[crosses] - wall[crosses])
        # Snap the intersection before clipping against the zero-width bound;
        # otherwise roundoff can make the collapsed dimension reject the line.
        points[:, slice_axis] = sim_min[slice_axis]
        distances = np.sum((points[:, None] - points[None, :]) ** 2, axis=-1)
        i, j = np.unravel_index(np.argmax(distances), distances.shape)
        start, end = points[i], points[j]
        length = np.linalg.norm(end - start)
        if length <= tol:
            return None
        valid, t0, t1 = self._clip_edges_to_bounds_batch(
            start[None, :],
            end[None, :],
            sim_min,
            sim_max,
            edge_clip_tolerance=tol,
            dtype=settings.gradient_dtype_float,
        )
        if not valid[0]:
            return None
        positions, weights = self._adaptive_edge_samples(
            length,
            dx,
            t0[0],
            t1[0],
            quadrature_sample_fraction=settings.quadrature_sample_fraction,
            gauss_quadrature_order=settings.gauss_quadrature_order,
            dtype=settings.gradient_dtype_float,
        )
        xyz = start + positions[:, None] * (end - start)
        xyz[:, slice_axis] = sim_min[slice_axis]

        # At each sample's extrusion coordinate, locate it on the offset profile edge.
        plane_axes = [dim for dim in range(3) if dim != self.axis]
        z_fraction = (xyz[:, self.axis] - wall[0, self.axis]) / (
            wall[3, self.axis] - wall[0, self.axis]
        )
        v0 = wall[0, plane_axes] + z_fraction[:, None] * (wall[3, plane_axes] - wall[0, plane_axes])
        v1 = wall[1, plane_axes] + z_fraction[:, None] * (wall[2, plane_axes] - wall[1, plane_axes])
        edge = v1 - v0
        s = np.sum((xyz[:, plane_axes] - v0) * edge, axis=1) / np.maximum(
            np.sum(edge**2, axis=1), 1e-20
        )
        dtype = settings.gradient_dtype_float
        return (
            xyz.astype(dtype, copy=False),
            np.clip(s, 0.0, 1.0).astype(dtype, copy=False),
            weights,
            length,
        )

    def _make_slab_face_sample_set(
        self, min_max_index: int, ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> SurfaceSampleSet | None:
        """Sample set for one of the two horizontal faces of a ``PolySlab``.

        The face is discretized into planar patches (a Gauss quadrature grid, or a
        line of segments for a degenerate cross-section); patch quadrature weights
        absorb the area elements so consumption is a plain weighted sum.
        """
        # rmin/rmax over the geometry and simulation box
        if np.isclose(self.slab_bounds[1] - self.slab_bounds[0], 0.0):
            log.warning(
                "Computing slab face derivatives for flat structures is not fully supported and "
                "may give zero for the derivative. Try using a structure with a small, but nonzero "
                "thickness for slab bound derivatives."
            )
        rmin, rmax = ctx.bounds_intersect
        _, (r1_min, r2_min) = self.pop_axis(rmin, axis=self.axis)
        _, (r1_max, r2_max) = self.pop_axis(rmax, axis=self.axis)
        ax_val = self.slab_bounds[min_max_index]

        # planar grid resolution, clipped to polygon bounding box
        face_verts = self.base_polygon if min_max_index == 0 else self.top_polygon
        face_poly = shapely.Polygon(face_verts).buffer(fp_eps)

        # limit the patch grid to the face that lives inside the simulation box
        poly_min_r1, poly_min_r2, poly_max_r1, poly_max_r2 = face_poly.bounds
        r1_min = max(r1_min, poly_min_r1)
        r1_max = min(r1_max, poly_max_r1)
        r2_min = max(r2_min, poly_min_r2)
        r2_max = min(r2_max, poly_max_r2)

        # intersect the polygon with the simulation bounds
        face_poly = face_poly.intersection(shapely.box(r1_min, r2_min, r1_max, r2_max))

        if (r1_max <= r1_min) and (r2_max <= r2_min):
            # the polygon does not intersect the current simulation slice
            return None

        # re-compute the extents after clipping to the polygon bounds
        extents = np.array([r1_max - r1_min, r2_max - r2_min])

        # choose surface or line sampling
        sample_fun = (
            self._slab_face_line_samples
            if np.isclose(extents, 0).any()
            else self._slab_face_surface_samples
        )
        return sample_fun(
            extents,
            r1_min,
            r1_max,
            r2_min,
            r2_max,
            ax_val,
            face_poly,
            min_max_index,
            ctx.spacing,
            settings.gradient_dtype_float,
        )

    def _slab_face_line_samples(
        self,
        extents: NDArray,
        r1_min: float,
        r1_max: float,
        r2_min: float,
        r2_max: float,
        ax_val: float,
        face_poly: shapely.Polygon,
        min_max_index: int,
        dx: float,
        dtype: DTypeLike,
    ) -> SurfaceSampleSet | None:
        """Handle degenerate line cross-section case"""
        from tidy3d.em.translate.sample_sets import (
            PolySlabSlabFaceMetadata,
            SurfaceSampleSet,
        )

        line_dim = 1 if np.isclose(extents[0], 0) else 0

        poly_min_r1, poly_min_r2, poly_max_r1, poly_max_r2 = face_poly.bounds
        if line_dim == 0:  # x varies, y is fixed
            l_min = max(r1_min, poly_min_r1)
            l_max = min(r1_max, poly_max_r1)
        else:  # y varies, x is fixed
            l_min = max(r2_min, poly_min_r2)
            l_max = min(r2_max, poly_max_r2)

        length = l_max - l_min
        if np.isclose(length, 0):
            return None

        n_seg = max(1, int(np.ceil(length / dx)))
        # Test inclusion before narrowing coordinates: float32 rounding can move
        # every point off a zero-width cross-section such as x=0.37.
        coords = np.linspace(l_min, l_max, 2 * n_seg + 1, dtype=float)[1::2]

        # build XY coordinates and in-plane direction vectors
        if line_dim == 0:
            xy = np.column_stack((coords, np.full_like(coords, r2_min)))
            dir_vec_plane = np.column_stack((np.ones_like(coords), np.zeros_like(coords)))
        else:
            xy = np.column_stack((np.full_like(coords, r1_min), coords))
            dir_vec_plane = np.column_stack((np.zeros_like(coords), np.ones_like(coords)))

        inside = shapely.contains_xy(face_poly, xy[:, 0], xy[:, 1])
        if not inside.any():
            return None

        xy = xy[inside]
        dir_vec_plane = dir_vec_plane[inside]
        n_pts = len(xy)

        centers_xyz = self.unpop_axis_vect(np.full(n_pts, ax_val, dtype=dtype), xy)
        areas = np.full(n_pts, length / n_seg, dtype=dtype)  # patch length

        normals_xyz = self.unpop_axis_vect(
            np.full(n_pts, -1 if min_max_index == 0 else 1, dtype=dtype),
            np.zeros_like(xy, dtype=dtype),
        )
        perps1_xyz = self.unpop_axis_vect(np.zeros(n_pts, dtype=dtype), dir_vec_plane)
        perps2_xyz = np.cross(normals_xyz, perps1_xyz)

        return SurfaceSampleSet.from_arrays(
            points=centers_xyz,
            normals=normals_xyz,
            perps1=perps1_xyz,
            perps2=perps2_xyz,
            weights=areas,
            metadata=PolySlabSlabFaceMetadata(min_max_index=min_max_index),
            pec_flat_perp_dims=(False, True),
        )

    def _slab_face_surface_samples(
        self,
        extents: NDArray,
        r1_min: float,
        r1_max: float,
        r2_min: float,
        r2_max: float,
        ax_val: float,
        face_poly: shapely.Polygon,
        min_max_index: int,
        dx: float,
        dtype: DTypeLike,
    ) -> SurfaceSampleSet | None:
        """2d surface samples on a Gauss quadrature grid"""
        from tidy3d.em.translate.sample_sets import (
            PolySlabSlabFaceMetadata,
            SurfaceSampleSet,
        )

        # uniform grid would use n1 x n2 points
        n1_uniform, n2_uniform = np.maximum(1, np.ceil(extents / dx).astype(int))

        # use ~1/2 Gauss points in each direction for similar accuracy
        n1 = max(2, n1_uniform // 2)
        n2 = max(2, n2_uniform // 2)

        g1, w1 = leggauss(n1, dtype)
        g2, w2 = leggauss(n2, dtype)

        coords1 = (0.5 * (r1_max - r1_min) * g1 + 0.5 * (r1_max + r1_min)).astype(dtype, copy=False)
        coords2 = (0.5 * (r2_max - r2_min) * g2 + 0.5 * (r2_max + r2_min)).astype(dtype, copy=False)

        r1_grid, r2_grid = np.meshgrid(coords1, coords2, indexing="ij")
        r1_flat = r1_grid.flatten()
        r2_flat = r2_grid.flatten()
        pts = np.column_stack((r1_flat, r2_flat))

        in_face = shapely.contains_xy(face_poly, pts[:, 0], pts[:, 1])
        if not in_face.any():
            return None

        xyz = self.unpop_axis_vect(np.full(in_face.sum(), ax_val, dtype=dtype), pts[in_face])
        n_patches = xyz.shape[0]

        normals_xyz = self.unpop_axis_vect(
            np.full(
                n_patches,
                -1 if min_max_index == 0 else 1,
                dtype=dtype,
            ),
            np.zeros((n_patches, 2), dtype=dtype),
        )
        perps1_xyz = self.unpop_axis_vect(
            np.zeros(n_patches, dtype=dtype),
            np.column_stack(
                (
                    np.ones(n_patches, dtype=dtype),
                    np.zeros(n_patches, dtype=dtype),
                )
            ),
        )
        perps2_xyz = self.unpop_axis_vect(
            np.zeros(n_patches, dtype=dtype),
            np.column_stack(
                (
                    np.zeros(n_patches, dtype=dtype),
                    np.ones(n_patches, dtype=dtype),
                )
            ),
        )

        w1_grid, w2_grid = np.meshgrid(w1, w2, indexing="ij")
        weights_flat = (w1_grid * w2_grid).flatten()[in_face]
        jacobian = 0.25 * (r1_max - r1_min) * (r2_max - r2_min)

        # area-based correction for non-rectangular domains (e.g. concave polygon)
        # for constant integrand, integral should equal polygon area
        sum_weights = np.sum(weights_flat)
        if sum_weights > 0:
            area_correction = face_poly.area / (sum_weights * jacobian)
            weights_flat = weights_flat * area_correction

        # weights stay in the configured gradient dtype; folding the jacobian into the
        # weights (instead of applying it after the field product, as the pre-split
        # integration did) reorders the rounding within the same precision class
        return SurfaceSampleSet.from_arrays(
            points=xyz,
            normals=normals_xyz,
            perps1=perps1_xyz,
            perps2=perps2_xyz,
            weights=weights_flat * jacobian,
            pec_flat_perp_dims=(False, False),
            metadata=PolySlabSlabFaceMetadata(min_max_index=min_max_index),
        )

    def _make_sidewall_sample_sets(
        self,
        sim_min: NDArray,
        sim_max: NDArray,
        is_2d: bool,
        dx: float,
        settings: GeometryAdjointSettings,
        vertices: NDArray,
    ) -> dict[PathType, SurfaceSampleSet]:
        """Sidewall sample sets from the supplied reference polygon in the input winding.

        Weights are the patch areas; the per-vertex scatter data (edge indices and
        parametric edge positions) travels in the metadata for consumption by
        ``_vertices_vjp_from_sample_set``.
        """
        from tidy3d.em.translate.sample_sets import (
            PolySlabSidewallMetadata,
            SurfaceSampleSet,
        )

        sim_extents = np.asarray(sim_max) - np.asarray(sim_min)
        collapsed_axes = np.flatnonzero(np.isclose(sim_extents, 0.0))
        slice_axis = (
            int(collapsed_axes[0])
            if len(collapsed_axes) == 1 and collapsed_axes[0] != self.axis and not is_2d
            else None
        )
        vertices, next_v, edges, basis = self._edge_geometry_arrays(
            vertices=vertices,
            dtype=float if slice_axis is not None else settings.gradient_dtype_float,
        )

        # collect patches once
        patch = self._collect_sidewall_patches(
            vertices=vertices,
            next_v=next_v,
            edges=edges,
            basis=basis,
            sim_min=sim_min,
            sim_max=sim_max,
            is_2d=is_2d,
            dx=dx,
            settings=settings,
            slice_axis=slice_axis,
        )

        # no patches -> no samples (zero gradient)
        if patch["centers"].shape[0] == 0:
            return {_POLYSLAB_SIDEWALL_KEY: SurfaceSampleSet.empty()}

        dz = patch["dz"]
        dz_surf = 1.0 if is_2d else dz / np.cos(self.sidewall_angle)

        # Line patches already compensate the surface-thickness factor in their weights.
        areas = patch["Ls"] * patch["s_weights"] * dz_surf
        if len(collapsed_axes) == 1 and collapsed_axes[0] == self.axis:
            # Compensate the normal's projection into the extrusion cross-section.
            areas = areas / np.cos(self.sidewall_angle)

        masks: dict[PathType, slice | NDArray] = {_POLYSLAB_SIDEWALL_KEY: slice(None)}
        if slice_axis is not None:
            # PEC policy is per set: physical lines and finite-area coplanar
            # fallback patches must remain separate, while sharing the same scatter.
            line = patch["is_line"]
            masks = {_POLYSLAB_SIDEWALL_KEY: line, _POLYSLAB_COPLANAR_SIDEWALL_KEY: ~line}
        sample_sets = {}
        for key, mask in masks.items():
            num_points = areas[mask].size
            if num_points == 0:
                if key == _POLYSLAB_SIDEWALL_KEY:
                    sample_sets[key] = SurfaceSampleSet.empty()
                continue
            point_index = np.arange(num_points)
            metadata = PolySlabSidewallMetadata(
                edge_indices=IndexedDataArray(
                    patch["edge_indices"][mask], coords={"index": point_index}
                ),
                s_vals=IndexedDataArray(patch["s_vals"][mask], coords={"index": point_index}),
            )
            sample_sets[key] = SurfaceSampleSet.from_arrays(
                points=patch["centers"][mask],
                normals=patch["normals"][mask],
                perps1=patch["perps1"][mask],
                perps2=patch["perps2"][mask],
                weights=areas[mask],
                metadata=metadata,
                pec_flat_perp_dims=(
                    False,
                    key == _POLYSLAB_SIDEWALL_KEY and (is_2d or slice_axis is not None),
                ),
            )
        return sample_sets

    @cached_property
    def _vertex_gradient_reference_polygon(self) -> NDArray:
        """Offset vertices with input ordering preserved for the vertex-gradient scatter.

        Polygon healing changes the vertex correspondence and is not differentiable.
        Reject such dilation rather than sampling a different polygon.
        """
        if math.isclose(self.dilation, 0) and self._has_vertical_sidewall:
            return self.vertices
        proper_vertices = polygons.proper_vertices(self.vertices)
        if len(proper_vertices) != len(self.vertices):
            raise AdjointError(
                "Vertex gradients for a 'PolySlab' with nonzero 'dilation' or "
                "'sidewall_angle' require distinct neighboring vertices. "
                "Remove repeated vertices, including "
                "a repeated closing vertex."
            )
        if math.isclose(self.dilation, 0):
            return self.vertices
        # core's dilation rule reports exactly the dilations that change the polygon's topology
        diagnostics = validate_polyslab(self._core.data)
        if any(found.code in _DILATION_EDGE_EVENTS for found in diagnostics):
            raise AdjointError(
                "Vertex gradients for a 'PolySlab' are not supported when 'dilation' "
                "changes the polygon topology. Reduce the magnitude of 'dilation'."
            )
        offset = self.dilation if self.is_ccw else -self.dilation
        return polygons.shift_vertices(np.array(self.vertices), offset)[0]

    def _edge_geometry_arrays(
        self,
        *,
        dtype: DTypeLike,
        vertices: NDArray | None = None,
        is_ccw: bool | None = None,
    ) -> tuple[NDArray, NDArray, NDArray, dict[str, NDArray]]:
        """Return (vertices, next_v, edges, basis) arrays for sidewall edge geometry."""
        if vertices is None:
            vertices = self.vertices
        # Subtract static coordinates before narrowing precision: subdivided edges
        # can be shorter than a float32 ulp at the polygon's global location.
        vertices = np.asarray(get_static(vertices), dtype=float)
        next_v = np.roll(vertices, -1, axis=0)
        edges = next_v - vertices
        basis = self.edge_basis_vectors(edges, is_ccw=is_ccw, dtype=dtype)
        return vertices, next_v, edges, basis

    def edge_basis_vectors(
        self,
        edges: NDArray,  # (N, 2)
        is_ccw: bool | None = None,
        dtype: DTypeLike | None = None,
    ) -> dict[str, NDArray]:  # (N, 3)
        """Normalized basis vectors for ``normal`` direction, ``slab`` tangent direction and ``edge``."""

        # ensure edges have consistent dtype
        if dtype is None:
            dtype = np.result_type(edges, float)
        edges = edges.astype(dtype, copy=False)

        num_vertices, _ = edges.shape
        zeros = np.zeros(num_vertices, dtype=dtype)
        ones = np.ones(num_vertices, dtype=dtype)

        # normalized vectors along edges
        edges_norm_in_plane = self.normalize_vect(edges)
        edges_norm_xyz = self.unpop_axis_vect(zeros, edges_norm_in_plane)

        # normalized vectors from base of edges to tops of edges
        cos_angle = np.cos(self.sidewall_angle)
        sin_angle = np.sin(self.sidewall_angle)
        slabs_axis_components = cos_angle * ones

        # create axis_norm as array directly to avoid tuple->array conversion in np.cross
        axis_norm = np.zeros(3, dtype=dtype)
        axis_norm[self.axis] = 1.0
        slab_normal_xyz = -sin_angle * np.cross(edges_norm_xyz, axis_norm)
        _, slab_normal_in_plane = self.pop_axis_vect(slab_normal_xyz)
        slabs_norm_xyz = self.unpop_axis_vect(slabs_axis_components, slab_normal_in_plane)

        # normalized vectors pointing in normal direction of edge
        # cross yields inward normal when the extrusion axis is y, so negate once for axis==1
        if is_ccw is None:
            is_ccw = self.is_ccw
        sign = (-1 if self.axis == 1 else 1) * (-1 if not is_ccw else 1)
        normals_norm_xyz = sign * np.cross(edges_norm_xyz, slabs_norm_xyz)

        return {
            "norm": normals_norm_xyz,
            "perp1": edges_norm_xyz,
            "perp2": slabs_norm_xyz,
        }

    def unpop_axis_vect(self, ax_coords: NDArray, plane_coords: NDArray) -> NDArray:
        """Combine coordinate along axis with coordinates on the plane tangent to the axis.

        ax_coords.shape == [N]
        plane_coords.shape == [N, 2]
        return shape == [N, 3]
        """
        n_pts = ax_coords.shape[0]
        arr_xyz = np.zeros((n_pts, 3), dtype=ax_coords.dtype)

        plane_axes = [i for i in range(3) if i != self.axis]

        arr_xyz[:, self.axis] = ax_coords
        arr_xyz[:, plane_axes] = plane_coords

        return arr_xyz

    def pop_axis_vect(self, coord: NDArray) -> tuple[NDArray, tuple[NDArray, NDArray]]:
        """Combine coordinate along axis with coordinates on the plane tangent to the axis.

        coord.shape == [N, 3]
        return shape == ([N], [N, 2]
        """

        arr_axis, arrs_plane = self.pop_axis(coord.T, axis=self.axis)
        arrs_plane = np.array(arrs_plane).T

        return arr_axis, arrs_plane

    @staticmethod
    def normalize_vect(arr: NDArray) -> NDArray:
        """normalize an array shaped (N, d) along the `d` axis and return (N, 1)."""
        norm = np.linalg.norm(arr, axis=-1, keepdims=True)
        norm = np.where(norm == 0, 1, norm)
        return arr / norm

    def translated(self, x: float, y: float, z: float) -> PolySlab:
        """Return a translated copy of this geometry.

        Parameters
        ----------
        x : float
            Translation along x.
        y : float
            Translation along y.
        z : float
            Translation along z.

        Returns
        -------
        :class:`PolySlab`
            Translated copy of this ``PolySlab``.
        """

        t_normal, t_plane = self.pop_axis((x, y, z), axis=self.axis)
        translated_vertices = np.array(self.vertices) + np.array(t_plane)[None, :]
        translated_slab_bounds = (self.slab_bounds[0] + t_normal, self.slab_bounds[1] + t_normal)
        return self.updated_copy(vertices=translated_vertices, slab_bounds=translated_slab_bounds)

    def scaled(self, x: float = 1.0, y: float = 1.0, z: float = 1.0) -> PolySlab:
        """Return a scaled copy of this geometry.

        Scaling changes the polygon vertices and extrusion bounds, keeping the
        sidewall-angle and dilation magnitudes fixed, as when magnifying a layout
        with unchanged fabrication settings. Circular-arc bulge magnitudes are
        also unchanged; nonuniform scaling of the vertices does not turn circular
        arcs into ellipses. This is not an affine transform of the complete solid.
        For that operation, use :class:`.Transformed` with its scaling matrix.
        Negative factors reflect the geometry; reflection along the slab axis
        swaps the reference plane and reverses the signed sidewall angle.

        Parameters
        ----------
        x : float = 1.0
            Scaling factor along x.
        y : float = 1.0
            Scaling factor along y.
        z : float = 1.0
            Scaling factor along z.

        Returns
        -------
        :class:`PolySlab`
            Scaled copy with unchanged fabrication parameters, apart from
            orientation changes under reflection.
        """
        factors = (x, y, z)
        if np.any(np.isclose(get_static(factors), 0)):
            raise Tidy3dError("Scaling factors cannot be zero or close to zero.")
        scale_normal, scale_in_plane = self.pop_axis(factors, axis=self.axis)
        scaled_bounds = tuple(scale_normal * bound for bound in self.slab_bounds)
        angle, reference_plane, bulges = self.sidewall_angle, self.reference_plane, self.bulges
        if get_static(scale_normal) < 0:
            scaled_bounds = scaled_bounds[::-1]
            angle = -angle
            reference_plane = {"bottom": "top", "middle": "middle", "top": "bottom"}[
                reference_plane
            ]
        if bulges is not None and get_static(scale_in_plane[0] * scale_in_plane[1]) < 0:
            bulges = -np.array(bulges)
        return self.updated_copy(
            vertices=self.vertices * np.array(scale_in_plane),
            slab_bounds=scaled_bounds,
            sidewall_angle=angle,
            reference_plane=reference_plane,
            bulges=bulges,
        )

    def rotated(self, angle: float, axis: Axis | Coordinate) -> PolySlab:
        """Return a rotated copy of this geometry.

        Parameters
        ----------
        angle : float
            Rotation angle (in radians).
        axis : Union[int, tuple[float, float, float]]
            Axis of rotation: 0, 1, or 2 for x, y, and z, respectively, or a 3D vector.

        Returns
        -------
        :class:`PolySlab`
            Rotated copy of this ``PolySlab``.
        """
        _, plane_axs = self.pop_axis([0, 1, 2], self.axis)
        if (isinstance(axis, int) and axis == self.axis) or (
            isinstance(axis, tuple) and all(axis[ax] == 0 for ax in plane_axs)
        ):
            verts_3d = np.zeros((3, self.vertices.shape[0]))
            verts_3d[plane_axs[0], :] = self.vertices[:, 0]
            verts_3d[plane_axs[1], :] = self.vertices[:, 1]
            rotation = RotationAroundAxis(angle=angle, axis=axis)
            rotated_vertices = rotation.rotate_vector(verts_3d)
            rotated_vertices = rotated_vertices[plane_axs, :].T
            return self.updated_copy(vertices=rotated_vertices)

        return super().rotated(angle=angle, axis=axis)

    def reflected(self, normal: Coordinate) -> PolySlab:
        """Return a reflected copy of this geometry.

        Parameters
        ----------
        normal : tuple[float, float, float]
            The 3D normal vector of the plane of reflection. The plane is assumed
            to pass through the origin (0,0,0).

        Returns
        -------
        :class:`PolySlab`
            Reflected copy of this ``PolySlab``.
        """
        if math.isclose(normal[self.axis], 0):
            _, plane_axs = self.pop_axis((0, 1, 2), self.axis)
            verts_3d = np.zeros((3, self.vertices.shape[0]))
            verts_3d[plane_axs[0], :] = self.vertices[:, 0]
            verts_3d[plane_axs[1], :] = self.vertices[:, 1]
            reflection = ReflectionFromPlane(normal=normal)
            reflected_vertices = reflection.reflect_vector(verts_3d)
            reflected_vertices = reflected_vertices[plane_axs, :].T
            reflected_bulges = None if self.bulges is None else -np.array(self.bulges)
            return self.updated_copy(vertices=reflected_vertices, bulges=reflected_bulges)

        return super().reflected(normal=normal)


class ComplexPolySlabBase(PolySlab):
    """Interface for dividing a complex polyslab where self-intersecting polygon can
    occur during extrusion. This class should not be used directly. Use instead
    :class:`plugins.polyslab.ComplexPolySlab`."""

    @classmethod
    def from_gds(
        cls,
        gds_cell: Cell,
        axis: Axis,
        slab_bounds: tuple[float, float],
        gds_layer: int,
        gds_dtype: int | None = None,
        gds_scale: PositiveFloat = 1.0,
        dilation: float = 0.0,
        sidewall_angle: float = 0,
        reference_plane: PlanePosition = "middle",
    ) -> list[PolySlab]:
        """Import :class:`.PolySlab` from a ``gdstk.Cell``.

        Merging must leave polygonal area without holes; otherwise :class:`.SetupError`
        is raised. For layouts with holes, see :meth:`.Geometry.from_gds`.

        Parameters
        ----------
        gds_cell : gdstk.Cell
            ``gdstk.Cell`` containing 2D geometric data.
        axis : int
            Integer index into the polygon's slab axis. (0,1,2) -> (x,y,z).
        slab_bounds: tuple[float, float]
            Minimum and maximum positions of the slab along ``axis``.
        gds_layer : int
            Layer index in the ``gds_cell``.
        gds_dtype : int = None
            Data-type index in the ``gds_cell``.
            If ``None``, imports all data for this layer into the returned list.
        gds_scale : float = 1.0
            Length scale used in GDS file in units of MICROMETER.
            For example, if gds file uses nanometers, set ``gds_scale=1e-3``.
            Must be positive.
        dilation : float = 0.0
            Dilation of the polygon in the base by shifting each edge along its
            normal outwards direction by a distance;
            a negative value corresponds to erosion.
        sidewall_angle : float = 0
            Angle of the sidewall.
            ``sidewall_angle=0`` (default) specifies vertical wall,
            while ``0<sidewall_angle<np.pi/2`` for the base to be larger than the top.
        reference_plane : PlanePosition = "middle"
            The position of the GDS layer. It can be at the ``bottom``, ``middle``,
            or ``top`` of the PolySlab. E.g. if ``axis=1``, ``bottom`` refers to the
            negative side of y-axis, and ``top`` refers to the positive side of y-axis.

        Returns
        -------
        list[:class:`.PolySlab`]
            List of :class:`.PolySlab` objects sharing ``axis`` and  slab bound properties.
        """

        from tidy3d.em.translate.geometry import from_core

        records = PolySlab._records_from_gds(
            gds_cell,
            axis,
            slab_bounds,
            gds_layer,
            gds_dtype,
            gds_scale,
            dilation,
            sidewall_angle,
            reference_plane,
            divide=True,
        )
        return [from_core(record) for record in records]

    @cached_property
    def geometry_group(self) -> base.GeometryGroup:
        """Divide a complex polyslab into a list of simple polyslabs, which
        are assembled into a :class:`.GeometryGroup`.

        Returns
        -------
        :class:`.GeometryGroup`
            GeometryGroup for a list of simple polyslabs divided from the complex
            polyslab.
        """
        return base.GeometryGroup(geometries=self.sub_polyslabs)

    @cached_property
    @at_core
    def sub_polyslabs(self) -> list[PolySlab]:
        """Divide a complex polyslab into a list of simple polyslabs.
        Only neighboring vertex-vertex crossing events are treated in this
        version.

        Returns
        -------
        list[PolySlab]
            A list of simple polyslabs.
        """
        fields = self.model_dump(exclude={TYPE_TAG_STR})
        return [
            PolySlab.model_validate(
                {
                    **fields,
                    "slab_bounds": part.slab_bounds,
                    "vertices": part.vertices,
                    "reference_plane": part.reference_plane,
                    "dilation": part.dilation,
                }
            )
            for part in self._core.geometry_group.data.geometries
        ]
