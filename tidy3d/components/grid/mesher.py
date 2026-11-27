"""Automatic nonuniform meshing. Core meshes; these methods forward to it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from flexcompute.em.grid.constants import UNSHADOWED_INTERVAL_SNAP_FACTOR

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.em.translate.grid import at_core, core_arguments, core_class_of, core_schema

if TYPE_CHECKING:
    from pydantic import NonNegativeFloat, NonNegativeInt, PositiveFloat
    from shapely.geometry import box as shapely_box
    from shapely.strtree import STRtree

    from tidy3d.components.structure import Structure, StructureType
    from tidy3d.components.types import ArrayFloat1D, Axis, Bound, CoordinateOptional

__all__ = [
    "UNSHADOWED_INTERVAL_SNAP_FACTOR",
    "GradedMesher",
    "Mesher",
    "MesherType",
]


class Mesher(Tidy3dBaseModel, ABC):
    """Abstract class for automatic meshing."""

    _core_schema = core_schema

    @abstractmethod
    def parse_structures(
        self,
        axis: Axis,
        structures: list[StructureType],
        wavelength: PositiveFloat,
        min_steps_per_wvl: NonNegativeInt,
        dl_min: NonNegativeFloat,
        dl_max: NonNegativeFloat,
        snapping_points: tuple[CoordinateOptional, ...] = (),
    ) -> tuple[ArrayFloat1D, ArrayFloat1D]:
        """Calculate the positions of all bounding box interfaces along a given axis."""

    @abstractmethod
    def insert_snapping_points(
        self,
        dl_min: NonNegativeFloat,
        axis: Axis,
        interval_coords: ArrayFloat1D,
        max_dl_list: ArrayFloat1D,
        snapping_points: list[CoordinateOptional],
    ) -> tuple[ArrayFloat1D, ArrayFloat1D]:
        """Insert snapping_points to the intervals."""

    @abstractmethod
    def make_grid_multiple_intervals(
        self,
        max_dl_list: ArrayFloat1D,
        len_interval_list: ArrayFloat1D,
        max_scale: float,
        is_periodic: bool,
    ) -> list[ArrayFloat1D]:
        """Create grid steps in multiple connecting intervals."""

    @staticmethod
    def structure_step(
        structure: Structure,
        wavelength: float,
        min_steps_per_wvl: float,
    ) -> ArrayFloat1D:
        """Get the minimum mesh required in a :class:`.Structure`. Special media are set to index of 1,
        which would usually make the medium ignored in the meshing, while the structure geometry
        would still be used to place grid boundaries.

        Parameters
        ----------
        structure : :class:`.Structure`
            A regular structure
        wavelength : float
            Wavelength to use for the step size and for dispersive media epsilon.
        min_steps_per_wvl : float
            Minimum requested steps per wavelength.
        """

    @staticmethod
    @at_core
    @core_arguments
    def make_shapely_box(bbox: Bound) -> shapely_box:
        """Make a shapely box out of bounds."""
        return core_class_of(GradedMesher).make_shapely_box(
            bbox=bbox,
        )


class GradedMesher(Mesher):
    """Implements automatic nonuniform meshing with a set minimum steps per wavelength and
    a graded mesh expanding from higher- to lower-resolution regions."""

    @at_core
    @core_arguments
    def insert_snapping_points(
        self,
        dl_min: NonNegativeFloat,
        axis: Axis,
        interval_coords: ArrayFloat1D,
        max_dl_list: ArrayFloat1D,
        snapping_points: list[CoordinateOptional],
    ) -> tuple[ArrayFloat1D, ArrayFloat1D]:
        """Insert snapping_points to the intervals.

        Parameters
        ----------
        dl_min: NonNegativeFloat
            Lower bound of grid size.
        axis : Axis
            Axis index along which to operate.
        interval_coords : ArrayFloat1D
            Coordinate of interval boundaries.
        max_dl_list : ArrayFloat1D
            Maximal allowed step size of each interval generated from `parse_structures`.
        snapping_points : list[CoordinateOptional]
            A set of points that enforce grid boundaries to pass through them.

        Returns
        -------
        interval_coords : Array
            An array of coordinates, where the first element is the simulation min boundary, the
            last element is the simulation max boundary, and the intermediate coordinates are all
            locations with a snapping_point or a structure has a bounding box edge along the
            specified axis. The boundaries are filtered such that no interval is smaller than the
            smallest of the ``max_steps``.
        max_steps : array_like
            An array of size ``interval_coords.size - 1`` giving the maximum grid step required in
            each ``interval_coords[i]:interval_coords[i+1]`` interval, depending on the materials
            in that interval, the supplied wavelength, and the minimum required step per wavelength.

        """
        return self._core_schema.insert_snapping_points(
            dl_min=dl_min,
            axis=axis,
            interval_coords=interval_coords,
            max_dl_list=max_dl_list,
            snapping_points=snapping_points,
        )

    @at_core
    @core_arguments
    def parse_structures(
        self,
        axis: Axis,
        structures: list[StructureType],
        wavelength: PositiveFloat,
        min_steps_per_wvl: NonNegativeInt,
        dl_min: NonNegativeFloat,
        dl_max: NonNegativeFloat,
        snapping_points: tuple[CoordinateOptional, ...] = (),
    ) -> tuple[ArrayFloat1D, ArrayFloat1D]:
        """Calculate the positions of all bounding box interfaces along a given axis.
        In this implementation, in most cases the complexity should be O(len(structures)**2),
        although the worst-case complexity may approach O(len(structures)**3).
        However this should only happen in some very contrived cases.

        Parameters
        ----------
        axis : Axis
            Axis index along which to operate.
        structures : list[StructureType]
            List of structures, with the simulation structure being the first item.
        wavelength : PositiveFloat
            Wavelength to use for the step size and for dispersive media epsilon.
        min_steps_per_wvl : NonNegativeInt
            Minimum requested steps per wavelength.
        dl_min: NonNegativeFloat
            Lower bound of grid size.
        dl_max: NonNegativeFloat
            Upper bound of grid size.
        snapping_points : tuple[CoordinateOptional, ...]
            Points made available as interval boundaries before unshadowed overrides are inserted.
            Only consumed when the structure list contains unshadowed overrides; the full
            insertion is done by the caller on the returned intervals.

        Returns
        -------
        interval_coords : Array
            An array of coordinates, where the first element is the simulation min boundary, the
            last element is the simulation max boundary, and the intermediate coordinates are all
            locations where a structure has a bounding box edge along the specified axis.
            The boundaries are filtered such that no interval is smaller than the smallest
            of the ``max_steps``.
        max_steps : array_like
            An array of size ``interval_coords.size - 1`` giving the maximum grid step required in
            each ``interval_coords[i]:interval_coords[i+1]`` interval, depending on the materials
            in that interval, the supplied wavelength, and the minimum required step per wavelength.
        """
        return self._core_schema.parse_structures(
            axis=axis,
            structures=structures,
            wavelength=wavelength,
            min_steps_per_wvl=min_steps_per_wvl,
            dl_min=dl_min,
            dl_max=dl_max,
            snapping_points=snapping_points,
        )

    @at_core
    @core_arguments
    def insert_bbox(
        self,
        intervals: dict[str, list],
        str_ind: int,
        str_bbox: ArrayFloat1D,
        bbox_contained_2d: list[ArrayFloat1D],
        min_step: float,
        structure_steps: ArrayFloat1D,
        unshadowed: bool,
    ) -> dict[str, list]:
        """Figure out where to place the bounding box coordinates of current structure.
        For both the left and the right bounds of the structure along the meshing direction,
        we check if they are not too close to an already existing coordinate, and if the
        structure is not completely covered by another structure at that location. Only then we
        add that boundary to the list of interval coordinates.
        For an unshadowed structure that refines grid size, the "too close" tolerance is widened
        to ``UNSHADOWED_INTERVAL_SNAP_FACTOR`` times its target grid size: a bound within that
        distance of an existing interval boundary snaps to it (no new interval) and the structure
        only lowers the grid size of the overlapped intervals; a bound farther than that still
        adds a new interval boundary so the refinement stays local. The widening is skipped when it
        would leave the structure spanning no interval (both bounds snapping to the same boundary, or
        the two bounds collapsing onto each other), so it splits and keeps its refinement instead. An
        unshadowed structure that does not refine grid size in an interval adds no boundary there.
        We also don't add the bounds if ``str_ind==0``, since the domain bounds have already
        been added to the interval coords at the start.
        We also compute ``indmin`` and ``indmax`` indexes into the list of intervals, such that
        the current structure is added to all intervals in the range (indmin, indmax).

        Parameters
        ----------
        intervals : dict[str, List]
            Dictionary containing the coordinates of the interval boundaries, and a list
            of lists of structures contained in each interval.
        str_ind : int
            Index of the current structure.
        str_bbox : ArrayFloat1D
            Bounding box of the current structure.
        bbox_contained_2d : list[ArrayFloat1D]
            List of 3D bounding boxes that contain the current structure in 2D.
        min_step : float
            Absolute minimum interval size to impose.
        structure_steps : ArrayFloat1D
            Maximal grid size in each structure.
        unshadowed : Bool
            Whether the current structure is unshadowed.

        Returns
        -------
        structure_too_small : bool
            True if the structure did not span any interval after coordinates were inserted. This
            would happen if the structure size is too small compared to the minimum step.

        Note
        ----
            This function modifies ``intervals`` in-place.
        """
        return self._core_schema.insert_bbox(
            intervals=intervals,
            str_ind=str_ind,
            str_bbox=str_bbox,
            bbox_contained_2d=bbox_contained_2d,
            min_step=min_step,
            structure_steps=structure_steps,
            unshadowed=unshadowed,
        )

    @staticmethod
    @at_core
    @core_arguments
    def reorder_structures(
        structures: list[StructureType],
    ) -> tuple[int, list[StructureType]]:
        """Reorder structure list to order as follows:
        1). simulation structure `str[0]` remains as the first structure;
        2). MeshOverrideStructures with ``shadow=False``;
        3). Structures other than 1),2),4);
        4). MeshOverrideStructures with ``enforce=True``.

        Parameters
        ----------
        structures : list[StructureType]
            List of structures, with the simulation structure being the first item.

        Returns
        -------
        tuple[int, list[StructureType]]
            The number of unenforced structures, reordered structure list

        """
        return core_class_of(GradedMesher).reorder_structures(
            structures=structures,
        )

    @staticmethod
    @at_core
    @core_arguments
    def filter_structures_effective_dl(
        structures: list[StructureType], axis: Axis
    ) -> list[StructureType]:
        """For :class:`.MeshOverrideStructure`, we allow ``dl`` along some axis
        to be ``None`` so that no override occurs along this axis.Here those
        structures with ``dl[axis]=None`` is filtered.

        Parameters
        ----------
        structures : list[StructureType]
            List of structures, with the simulation structure being the first item.
        axis : Axis
            Axis index to place last.

        Returns
        -------
        list[StructureType]
            A list of filtered structures whose ``dl`` along this axis is not ``None``.
        """
        return core_class_of(GradedMesher).filter_structures_effective_dl(
            structures=structures,
            axis=axis,
        )

    @staticmethod
    @at_core
    @core_arguments
    def structure_step(
        structure: Structure,
        wavelength: float,
        min_steps_per_wvl: float,
    ) -> ArrayFloat1D:
        """Get the minimum mesh required in a :class:`.Structure`. Special media are set to index of 1,
        which would usually make the medium ignored in the meshing, while the structure geometry
        would still be used to place grid boundaries.

        Parameters
        ----------
        structure : :class:`.Structure`
            A regular structure
        wavelength : float
            Wavelength to use for the step size and for dispersive media epsilon.
        min_steps_per_wvl : float
            Minimum requested steps per wavelength.
        """
        return core_class_of(GradedMesher).structure_step(
            structure=structure,
            wavelength=wavelength,
            min_steps_per_wvl=min_steps_per_wvl,
        )

    @staticmethod
    @at_core
    @core_arguments
    def structure_steps(
        structures: list[StructureType],
        wavelength: float,
        min_steps_per_wvl: float,
        dl_min: NonNegativeFloat,
        dl_max: NonNegativeFloat,
        axis: Axis,
    ) -> ArrayFloat1D:
        """Get the minimum mesh required in each structure. Special media are set to index of 1,
        which would usually make the medium ignored in the meshing, while the structure geometry
        would still be used to place grid boundaries.

        Parameters
        ----------
        structures : list[Structure]
            List of structures, with the simulation structure being the first item.
        wavelength : float
            Wavelength to use for the step size and for dispersive media epsilon.
        min_steps_per_wvl : float
            Minimum requested steps per wavelength.
        dl_min: NonNegativeFloat
            Lower bound of grid size.
        dl_max: NonNegativeFloat
            Upper bound of grid size.
        axis : Axis
            Axis index along which to operate.
        """
        return core_class_of(GradedMesher).structure_steps(
            structures=structures,
            wavelength=wavelength,
            min_steps_per_wvl=min_steps_per_wvl,
            dl_min=dl_min,
            dl_max=dl_max,
            axis=axis,
        )

    @staticmethod
    @at_core
    @core_arguments
    def rotate_structure_bounds(structures: list[StructureType], axis: Axis) -> list[ArrayFloat1D]:
        """Get structure bounding boxes with a given ``axis`` rotated to z.

        Parameters
        ----------
        structures : list[StructureType]
            List of structures, with the simulation structure being the first item.
        axis : Axis
            Axis index to place last.

        Returns
        -------
        list[ArrayFloat1D]
            A list of the bounding boxes of shape ``(2, 3)`` for each structure, with the bounds
            along ``axis`` being ``(:, 2)``.
        """
        return core_class_of(GradedMesher).rotate_structure_bounds(
            structures=structures,
            axis=axis,
        )

    @staticmethod
    @at_core
    @core_arguments
    def bounds_2d_tree(struct_bbox: list[ArrayFloat1D]) -> STRtree:
        """Make a shapely Rtree for the 2D bounding boxes of all structures in the plane
        perpendicular to the meshing axis."""
        return core_class_of(GradedMesher).bounds_2d_tree(
            struct_bbox=struct_bbox,
        )

    @staticmethod
    @at_core
    @core_arguments
    def contained_2d(bbox0: ArrayFloat1D, query_bbox: list[ArrayFloat1D]) -> list[ArrayFloat1D]:
        """Return a list of all bounding boxes among ``query_bbox`` that contain ``bbox0`` in 2D."""
        return core_class_of(GradedMesher).contained_2d(
            bbox0=bbox0,
            query_bbox=query_bbox,
        )

    @staticmethod
    @at_core
    @core_arguments
    def contains_3d(bbox0: ArrayFloat1D, query_bbox: list[ArrayFloat1D]) -> list[int]:
        """Return a list of all indexes of bounding boxes in the ``query_bbox`` list that ``bbox0``
        fully contains."""
        return core_class_of(GradedMesher).contains_3d(
            bbox0=bbox0,
            query_bbox=query_bbox,
        )

    @staticmethod
    @at_core
    @core_arguments
    def is_close(coord: float, interval_coords: list[float], coord_ind: int, atol: float) -> bool:
        """Check if a given ``coord`` is within ``atol`` of an interval coordinate at a given
        interval index. If the index is out of bounds, return ``False``."""
        return core_class_of(GradedMesher).is_close(
            coord=coord,
            interval_coords=interval_coords,
            coord_ind=coord_ind,
            atol=atol,
        )

    @staticmethod
    @at_core
    @core_arguments
    def is_contained(normal_pos: float, contained_2d: list[ArrayFloat1D]) -> bool:
        """Check if a given ``normal_pos`` along the meshing direction is contained inside any
        of the bounding boxes that are in the ``contained_2d`` list.
        """
        return core_class_of(GradedMesher).is_contained(
            normal_pos=normal_pos,
            contained_2d=contained_2d,
        )

    @staticmethod
    @at_core
    @core_arguments
    def filter_min_step(
        interval_coords: list[float], max_steps: list[float]
    ) -> tuple[list[float], list[float]]:
        """Filter intervals that are smaller than the absolute smallest of the ``max_steps``."""
        return core_class_of(GradedMesher).filter_min_step(
            interval_coords=interval_coords,
            max_steps=max_steps,
        )

    @at_core
    @core_arguments
    def make_grid_multiple_intervals(
        self,
        max_dl_list: ArrayFloat1D,
        len_interval_list: ArrayFloat1D,
        max_scale: float,
        is_periodic: bool,
    ) -> list[ArrayFloat1D]:
        """Create grid steps in multiple connecting intervals of length specified by
        ``len_interval_list``. The maximal allowed step size in each interval is given by
        ``max_dl_list``. The maximum ratio between neighboring steps is bounded by ``max_scale``.

        Parameters
        ----------
        max_dl_list : ArrayFloat1D
            Maximal allowed step size of each interval.
        len_interval_list : ArrayFloat1D
            A list of interval lengths
        max_scale : float
            Maximal ratio between consecutive steps.
        is_periodic : bool
            Apply periodic boundary condition or not.

        Returns
        -------
        list[ArrayFloat1D]
            A list of of step sizes in each interval.
        """
        return self._core_schema.make_grid_multiple_intervals(
            max_dl_list=max_dl_list,
            len_interval_list=len_interval_list,
            max_scale=max_scale,
            is_periodic=is_periodic,
        )

    @at_core
    @core_arguments
    def grid_multiple_interval_analy_refinement(
        self,
        max_dl_list: ArrayFloat1D,
        len_interval_list: ArrayFloat1D,
        max_scale: float,
        is_periodic: bool,
    ) -> tuple[ArrayFloat1D, ArrayFloat1D]:
        """Analytical refinement for multiple intervals. "analytical" meaning we allow
        non-integar step sizes, so that we don't consider snapping here.

        Parameters
        ----------
        max_dl_list : ArrayFloat1D
            Maximal allowed step size of each interval.
        len_interval_list : ArrayFloat1D
            A list of interval lengths
        max_scale : float
            Maximal ratio between consecutive steps.
        is_periodic : bool
            Apply periodic boundary condition or not.

        Returns
        -------
        tuple[ArrayFloat1D, ArrayFloat1D]
            left and right step sizes of each interval.
        """
        return self._core_schema.grid_multiple_interval_analy_refinement(
            max_dl_list=max_dl_list,
            len_interval_list=len_interval_list,
            max_scale=max_scale,
            is_periodic=is_periodic,
        )

    @at_core
    @core_arguments
    def make_grid_in_interval(
        self,
        left_neighbor_dl: float,
        right_neighbor_dl: float,
        max_dl: float,
        max_scale: float,
        len_interval: float,
    ) -> ArrayFloat1D:
        """Create a set of grid steps in an interval of length ``len_interval``,
        with first step no larger than ``max_scale * left_neighbor_dl`` and last step no larger than
        ``max_scale * right_neighbor_dl``, with maximum ratio ``max_scale`` between
        neighboring steps. All steps should be no larger than ``max_dl``.

        Parameters
        ----------
        left_neighbor_dl : float
            Step size to left boundary of the interval.
        right_neighbor_dl : float
            Step size to right boundary of the interval.
        max_dl : float
            Maximal step size within the interval.
        max_scale : float
            Maximal ratio between consecutive steps.
        len_interval: float
            Length of the interval.

        Returns
        -------
        ArrayFloat1D
            A list of step sizes in the interval.
        """
        return self._core_schema.make_grid_in_interval(
            left_neighbor_dl=left_neighbor_dl,
            right_neighbor_dl=right_neighbor_dl,
            max_dl=max_dl,
            max_scale=max_scale,
            len_interval=len_interval,
        )

    @staticmethod
    @at_core
    @core_arguments
    def grid_grow_plateau_decrease_in_interval(
        left_dl: float,
        right_dl: float,
        max_dl: float,
        max_scale: float,
        len_interval: float,
    ) -> ArrayFloat1D:
        """In an interval, grid grows, plateau, and decrease, resembling Lambda letter but
        with plateau in the connection part..

        Parameters
        ----------
        left_dl : float
            Step size at the left boundary.
        right_dl : float
            Step size at the right boundary.
        max_dl : float
            Maximal step size within the interval.
        max_scale : float
            Maximal ratio between consecutive steps.
        len_interval : float
            Length of the interval.
        """
        return core_class_of(GradedMesher).grid_grow_plateau_decrease_in_interval(
            left_dl=left_dl,
            right_dl=right_dl,
            max_dl=max_dl,
            max_scale=max_scale,
            len_interval=len_interval,
        )

    @staticmethod
    @at_core
    @core_arguments
    def grid_grow_decrease_in_interval(
        left_dl: float,
        right_dl: float,
        max_scale: float,
        len_interval: float,
    ) -> ArrayFloat1D:
        """In an interval, grid grows, and decrease, resembling Lambda letter.

        Parameters
        ----------
        left_dl : float
            Step size at the left boundary.
        right_dl : float
            Step size at the right boundary.
        max_scale : float
            Maximal ratio between consecutive steps.
        len_interval : float
            Length of the interval.
        """
        return core_class_of(GradedMesher).grid_grow_decrease_in_interval(
            left_dl=left_dl,
            right_dl=right_dl,
            max_scale=max_scale,
            len_interval=len_interval,
        )

    @staticmethod
    @at_core
    @core_arguments
    def grid_grow_plateau_in_interval(
        small_dl: float,
        large_dl: float,
        max_scale: float,
        len_interval: float,
    ) -> ArrayFloat1D:
        """In an interval, grid grows, then plateau.

        Parameters
        ----------
        small_dl : float
            The smaller one of step size at the left and right boundaries.
        large_dl : float
            The larger one of step size at the left and right boundaries.
        max_scale : float
            Maximal ratio between consecutive steps.
        len_interval : float
            Length of the interval.

        Returns
        -------
        ArrayFloat1D
            A list of step sizes in the interval, in ascending order.
        """
        return core_class_of(GradedMesher).grid_grow_plateau_in_interval(
            small_dl=small_dl,
            large_dl=large_dl,
            max_scale=max_scale,
            len_interval=len_interval,
        )

    @staticmethod
    @at_core
    @core_arguments
    def grid_grow_in_interval(
        small_dl: float,
        max_scale: float,
        len_interval: float,
    ) -> ArrayFloat1D:
        """Mesh simply grows in an interval.

        Parameters
        ----------
        small_dl : float
            The smaller one of step size at the left and right boundaries.
        max_scale : float
            Maximal ratio between consecutive steps.
        len_interval : float
            Length of the interval.

        Returns
        -------
        ArrayFloat1D
            A list of step sizes in the interval, in ascending order.
        """
        return core_class_of(GradedMesher).grid_grow_in_interval(
            small_dl=small_dl,
            max_scale=max_scale,
            len_interval=len_interval,
        )

    @staticmethod
    @at_core
    @core_arguments
    def grid_type_in_interval(
        left_dl: float,
        right_dl: float,
        max_dl: float,
        max_scale: float,
        len_interval: float,
    ) -> int:
        """Mesh type check (in an interval).

        Parameters
        ----------
        left_dl : float
            Step size at left boundary of the interval.
        right_dl : float
            Step size at right boundary of the interval.
        max_dl : float
            Maximal step size within the interval.
        max_scale : float
            Maximal ratio between consecutive steps.
        len_interval: float
            Length of the interval.

        Returns
        -------
        grid_type : int
            -1 for single pixel grid
            0 for uniform grid
            1 for small to large to optionally plateau grid
            2 for small to large to optionally plateau to small grid
        """
        return core_class_of(GradedMesher).grid_type_in_interval(
            left_dl=left_dl,
            right_dl=right_dl,
            max_dl=max_dl,
            max_scale=max_scale,
            len_interval=len_interval,
        )


MesherType = GradedMesher
