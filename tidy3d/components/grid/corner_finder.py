"""Find corners of structures on a 2D plane."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from flexcompute.em.grid.constants import (
    AXIS_ALIGNED_ANGLE_THRESHOLD,
    CORNER_ANGLE_THRESOLD,
    N_SHAPELY_QUAD_SEGS,
    SHAPELY_CLEANUP,
)
from pydantic import Field, PositiveFloat, PositiveInt

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.constants import inf
from tidy3d.em.translate.grid import at_core, core_arguments, core_schema

if TYPE_CHECKING:
    from tidy3d.components.structure import Structure
    from tidy3d.components.types import ArrayFloat2D, Axis
__all__ = [
    "AXIS_ALIGNED_ANGLE_THRESHOLD",
    "CORNER_ANGLE_THRESOLD",
    "N_SHAPELY_QUAD_SEGS",
    "SHAPELY_CLEANUP",
    "CornerFinderSpec",
]


class CornerFinderSpec(Tidy3dBaseModel):
    """Specification for corner detection on a 2D plane."""

    _core_schema = core_schema

    medium: Literal["metal", "dielectric", "all"] = Field(
        default="metal",
        title="Material Type For Corner Identification",
        description="Find corners of structures made of :class:`.Medium`, "
        "which can take value ``metal`` for PEC and lossy metal, ``dielectric`` "
        "for non-metallic materials, and ``all`` for all materials.",
    )

    angle_threshold: float = Field(
        default=CORNER_ANGLE_THRESOLD,
        title="Angle Threshold In Corner Identification",
        description="A vertex is qualified as a corner if the angle spanned by its two edges "
        "is larger than the supplementary angle of "
        "this threshold value.",
        ge=0,
        lt=np.pi,
    )

    distance_threshold: PositiveFloat | None = Field(
        default=None,
        title="Distance Threshold In Corner Identification",
        description="If not ``None`` and the distance of the vertex to its neighboring vertices "
        "is below the threshold value based on Douglas-Peucker algorithm, the vertex is disqualified as a corner.",
    )

    axis_aligned_angle_threshold: float = Field(
        default=AXIS_ALIGNED_ANGLE_THRESHOLD,
        title="Axis-Alignment Angle Threshold For Edge Refinement",
        description="An in-plane edge is treated as axis-aligned "
        "when its direction is within this angle of the nearest in-plane axis. "
        "Given in radians, like ``angle_threshold``.",
        ge=0,
        lt=np.pi / 4,
    )

    corner_rounding_collapse_extent: PositiveFloat | None = Field(
        default=None,
        title="Corner Rounding Collapse Extent",
        description="If not ``None``, collapse a small rounded or chamfered corner chain bounded "
        "by straight support edges, convex or concave, back to the support-line intersection "
        "when its local in-plane extent stays below this value and the recovered sharp corner "
        "would pass ``angle_threshold``. Useful for imported GDS/STL polygons whose sharp "
        "corners were discretized into short segments.",
    )

    concave_resolution: PositiveInt | None = Field(
        default=None,
        title="Concave Region Resolution.",
        description="Specifies number of steps to use for determining `dl_min` based on concave featues."
        "If set to ``None``, then the corresponding `dl_min` reduction is not applied.",
    )

    convex_resolution: PositiveInt | None = Field(
        default=None,
        title="Convex Region Resolution.",
        description="Specifies number of steps to use for determining `dl_min` based on convex featues."
        "If set to ``None``, then the corresponding `dl_min` reduction is not applied.",
    )

    mixed_resolution: PositiveInt | None = Field(
        default=None,
        title="Mixed Region Resolution.",
        description="Specifies number of steps to use for determining `dl_min` based on mixed featues."
        "If set to ``None``, then the corresponding `dl_min` reduction is not applied.",
    )

    @at_core
    @core_arguments
    def corners(
        self,
        normal_axis: Axis,
        coord: float,
        structure_list: list[Structure],
        center: tuple[float, float, float] = [0, 0, 0],
        size: tuple[float, float, float] = [inf, inf, inf],
        interior_disjoint_geometries: bool = False,
        keep_metal_only: bool = False,
    ) -> ArrayFloat2D:
        """On a 2D plane specified by axis = `normal_axis` and coordinate `coord`, find out corners of merged
        geometries made of `medium`.


        Parameters
        ----------
        normal_axis : Axis
            Axis normal to the 2D plane.
        coord : float
            Position of plane along the normal axis.
        structure_list : list[Structure]
            list of structures present in simulation.
        interior_disjoint_geometries: bool = False
            If ``True``, geometries made of different materials on the plane must not be overlapping.
        center : tuple[float, float, float]=[0, 0, 0]
            Center of the 2D plane (coordinate along ``axis`` is ignored).
        size : tuple[float, float, float]=[inf, inf, inf]
            Size of the 2D plane (size along ``axis`` is ignored).
        keep_metal_only: bool = False
            If ``True``, drop all other structures that are not made of metal.
        Returns
        -------
        ArrayFloat2D
            Corner coordinates.
        """
        return self._core_schema.corners(
            normal_axis=normal_axis,
            coord=coord,
            structure_list=structure_list,
            center=center,
            size=size,
            interior_disjoint_geometries=interior_disjoint_geometries,
            keep_metal_only=keep_metal_only,
        )
