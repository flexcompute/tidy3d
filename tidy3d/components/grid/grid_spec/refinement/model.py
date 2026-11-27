"""Canonical grid-refinement models."""

from __future__ import annotations

from typing import Literal

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
)

from tidy3d.components.geometry.base import Box
from tidy3d.components.grid.corner_finder import CornerFinderSpec
from tidy3d.components.types import Axis
from tidy3d.em.translate.grid import core_schema

from .grid_refinement import GridRefinement


class LayerRefinementSpec(Box):
    """Specification for automatic mesh refinement and snapping in layered structures. Structure corners
    on the cross section perpendicular to layer thickness direction can be automatically identified. Subsequently,
    mesh is snapped and refined around the corners. Mesh can also be refined and snapped around the bounds along
    the layer thickness direction.

    Note
    ----

    Corner detection is performed on a 2D plane sitting in the middle of the layer. If the layer is finite
    along inplane axes, corners outside the bounds are discarded.

    Note
    ----

    This class only takes effect when :class:`.AutoGrid` is applied.

    Example
    -------
    >>> layer_spec = LayerRefinementSpec(axis=2, center=(0,0,0), size=(2, 3, 1))

    """

    axis: Axis = Field(
        title="Axis",
        description="Specifies dimension of the layer normal axis (0,1,2) -> (x,y,z).",
    )

    min_steps_along_axis: PositiveFloat | None = Field(
        default=None,
        title="Minimal Number Of Steps Along Axis",
        description="If not ``None`` and the thickness of the layer is nonzero, set minimal "
        "number of steps discretizing the layer thickness.",
    )

    bounds_refinement: GridRefinement | None = Field(
        default=None,
        title="Mesh Refinement Factor Around Layer Bounds",
        description="If not ``None``, refine mesh around minimum and maximum positions "
        "of the layer along normal axis dimension. If `min_steps_along_axis` is also specified, "
        "refinement here is only applied if it sets a smaller grid size.",
    )

    bounds_snapping: Literal["bounds", "lower", "upper", "center"] | None = Field(
        default="lower",
        title="Placing Grid Snapping Point Along Axis",
        description="If not ``None``, enforcing grid boundaries to pass through ``lower``, "
        "``center``, or ``upper`` position of the layer; or both ``lower`` and ``upper`` with ``bounds``.",
    )

    corner_finder: CornerFinderSpec | None = Field(
        default_factory=CornerFinderSpec,
        title="Inplane Corner Detection Specification",
        description="Specification for inplane corner detection. Inplane mesh refinement "
        "is based on the coordinates of those corners.",
    )

    corner_snapping: bool = Field(
        default=True,
        title="Placing Grid Snapping Point At Corners",
        description="If ``True`` and ``corner_finder`` is not ``None``, enforcing inplane "
        "grid boundaries to pass through corners of geometries specified by ``corner_finder``.",
    )

    corner_refinement: GridRefinement | None = Field(
        default_factory=GridRefinement,
        title="Inplane Mesh Refinement Factor Around Corners",
        description="If not ``None`` and ``corner_finder`` is not ``None``, refine mesh around "
        "corners of geometries specified by ``corner_finder``. The refined grid size is "
        "the finer of this field and the effective in-plane edge refinement "
        "(see ``in_plane_edge_refinement``).",
    )

    in_plane_edge_refinement: GridRefinement | Literal["mirror_corner"] | None = Field(
        default="mirror_corner",
        title="Inplane Mesh Refinement Along Axis-Unaligned Edges",
        description="Refine mesh along in-plane edges; enabled only when ``corner_finder`` "
        "is not ``None``. ``'mirror_corner'`` (default) uses ``corner_refinement``'s grid size; "
        "``None`` disables edge refinement; and a :class:`.GridRefinement` sets an explicit edge grid size. "
        "Internally, we classify edges into axis-aligned edges (handled already by ``corner_refinement``), and "
        "axis-unaligned edges. The classification is based on the edge angle "
        "relative to a threshold value defined by ``corner_finder.axis_aligned_angle_threshold``.",
    )

    min_steps_per_geometry: PositiveFloat | None = Field(
        default=2,
        title="Minimum Grid Steps Across A Small Geometry",
        description="If not ``None`` and ``corner_finder`` is not ``None``, sets the minimum "
        "number of grid cells to place across each disjoint geometry made of the medium "
        "specified by ``corner_finder``, ensuring small features are not under-resolved.",
    )

    refinement_inside_sim_only: bool = Field(
        default=True,
        title="Apply Refinement Only To Features Inside Simulation Domain",
        description="If ``True``, only apply mesh refinement to features such as corners inside "
        "the simulation domain; If ``False``, features outside the domain can take effect "
        "along the dimensions where the projection of the feature "
        "and the projection of the simulation domain overlaps.",
    )

    gap_meshing_iters: NonNegativeInt = Field(
        default=1,
        title="Gap Meshing Iterations",
        description="If ``corner_finder`` is not ``None``, number of recursive iterations for "
        "resolving thin gaps. "
        "The underlying algorithm detects gaps contained in a single cell and places a snapping plane at the gaps's centers.",
    )

    dl_min_from_gap_width: bool = Field(
        default=True,
        title="Set ``dl_min`` from Estimated Gap Width",
        description="Take into account autodetected minimal PEC gap width when determining ``dl_min``. "
        "This only applies if ``dl_min`` in ``AutoGrid`` specification is not set.",
    )

    interior_disjoint_geometries: bool = Field(
        default=True,
        title="Geometries Are Interior-Disjoint",
        description="If ``True``, geometries made of different materials on the plane must not be overlapping. "
        "This can speed up the performance "
        "of corner finder when there are many structures crossing the plane.",
    )


from .construction import from_bounds, from_layer_bounds, from_structures  # noqa: E402
from .edges import (  # noqa: E402
    generate_override_structures,
    generate_snapping_points,
    suggested_dl_min,
)
from .properties import center_axis, length_axis  # noqa: E402

LayerRefinementSpec._core_schema = core_schema
LayerRefinementSpec.from_layer_bounds = classmethod(from_layer_bounds)
LayerRefinementSpec.from_bounds = classmethod(from_bounds)
LayerRefinementSpec.from_structures = classmethod(from_structures)
LayerRefinementSpec.length_axis = property(length_axis)
LayerRefinementSpec.center_axis = property(center_axis)
LayerRefinementSpec.suggested_dl_min = suggested_dl_min
LayerRefinementSpec.generate_snapping_points = generate_snapping_points
LayerRefinementSpec.generate_override_structures = generate_override_structures
