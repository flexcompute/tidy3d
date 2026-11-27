"""Snapping boxes and points onto a grid. Core snaps; these forward to it.

These take a :class:`.Grid`, so they sit beside the grid rather than in the
geometry package, which must not depend on it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from flexcompute.em.grid.constants import SnapBehavior, SnapLocation
from pydantic import Field, NonNegativeInt

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.geometry.base.box import Box
from tidy3d.constants import fp_eps
from tidy3d.em.translate.grid import at_core, core_box, core_schema, core_snapping

if TYPE_CHECKING:
    from tidy3d.components.grid.grid import Grid
    from tidy3d.components.types import (
        ArrayLike,
        Bound,
        Coordinate,
        Direction,
    )

__all__ = [
    "SnapBehavior",
    "SnapLocation",
    "SnappingSpec",
    "find_snap_location",
    "get_closest_value",
    "snap_box_to_grid",
    "snap_point_to_grid",
]


class SnappingSpec(Tidy3dBaseModel):
    """Specifies how to apply grid snapping along each dimension."""

    _core_schema = core_schema

    location: tuple[SnapLocation, SnapLocation, SnapLocation] = Field(
        title="Location",
        description="Describes which positions in the grid will be considered for snapping.",
    )

    behavior: tuple[SnapBehavior, SnapBehavior, SnapBehavior] = Field(
        title="Behavior",
        description="Describes how snapping positions will be chosen.",
    )

    margin: tuple[NonNegativeInt, NonNegativeInt, NonNegativeInt] | None = Field(
        default=(0, 0, 0),
        title="Margin",
        description="Number of additional grid points to consider when expanding or contracting "
        "during snapping. Only applies when ``SnapBehavior`` is ``Expand`` or ``Contract``.",
    )


def find_snap_location(
    coords: np.ndarray,
    value: float,
    side: str,
    rel_tol: float = fp_eps,
    abs_tol: float = fp_eps,
) -> int:
    """Find the index of the nearest coordinate that bounds ``value``.

    Parameters
    ----------
    coords : np.ndarray
        Non-empty, strictly increasing 1-D array of coordinate values.
    value : float
        The value to locate in ``coords``.
    side : str
        ``"lower"`` selects the coordinate at or below ``value``.
        ``"upper"`` selects the coordinate at or above ``value``.
        If ``value`` is within tolerance of a coordinate, that coordinate is chosen.
        Values outside the coordinate range snap to the nearest endpoint.
    rel_tol, abs_tol : float
        Tolerances passed to ``math.isclose``.

    Returns
    -------
    int
        Index into ``coords``.
    """
    return core_snapping().find_snap_location(coords, value, side, rel_tol, abs_tol)


def get_closest_value(test: float, coords: ArrayLike, upper_bound_idx: int) -> float:
    """Helper to choose the closest value in an array to a given test value,
    using the index of the upper bound. The ``upper_bound_idx`` corresponds to the first value in
    the ``coords`` array which is greater than or equal to the test value.
    """
    return core_snapping().get_closest_value(test, coords, upper_bound_idx)


@at_core
def snap_box_to_grid(grid: Grid, box: Box, snap_spec: SnappingSpec, rtol: float = fp_eps) -> Box:
    """Snaps a :class:`.Box` to the grid, so that the boundaries of the box are aligned with grid
    centers or boundaries. The way in which each dimension of the ``box`` is snapped to the grid
    is controlled by ``snap_spec``.
    """
    snapped = core_snapping().snap_box_to_grid(
        grid._core_schema, core_box(box), snap_spec._core_schema, rtol
    )
    # Core sees plain values; an axis that does not snap keeps the box's own, possibly traced,
    # bounds.
    bounds = [list(side) for side in snapped.bounds]
    for axis, behavior in enumerate(snap_spec.behavior):
        if behavior == SnapBehavior.Off:
            bounds[0][axis], bounds[1][axis] = box.bounds[0][axis], box.bounds[1][axis]
    return Box.from_bounds(*bounds)


@at_core
def snap_point_to_grid(
    grid: Grid, point: Coordinate, snap_location: tuple[SnapLocation, SnapLocation, SnapLocation]
) -> Coordinate:
    """Snaps a :class:`.Coordinate` to the grid, so that it is coincident with grid centers or
    boundaries. The way in which each dimension of the ``point`` is snapped to the grid is
    controlled by ``snap_location``.
    """
    return core_snapping().snap_point_to_grid(grid._core_schema, point, snap_location)


@at_core
def _shift_value_signed(
    obj: Box,
    grid: Grid,
    bounds: Bound,
    direction: Direction,
    shift: int,
    name: str | None = None,
) -> float:
    """Calculate the signed distance corresponding to moving the object by ``shift`` number
    of cells in the positive or negative ``direction`` along the dimension given by
    ``obj._normal_axis``.
    """
    return core_snapping()._shift_value_signed(
        obj=core_box(obj),
        grid=grid._core_schema,
        bounds=bounds,
        direction=direction,
        shift=shift,
        name=f"A '{obj.type}'" if name is None else name,
    )


def _shift_object(obj: Box, grid: Grid, bounds: Bound, direction: Direction, shift: int) -> Box:
    """Move a plane-like object by ``shift`` number
    of cells in the positive or negative ``direction`` along the dimension given by
    ``obj._normal_axis``.

    Only the normal-axis coordinate of ``center`` moves, and ``updated_copy`` re-runs the object's
    validators on the result. A check relating ``center`` to another field the shift does not touch
    must therefore live above this call, on the object as supplied.
    """
    shift = _shift_value_signed(obj=obj, grid=grid, bounds=bounds, direction=direction, shift=shift)
    new_center = np.array(obj.center)
    new_center[obj._normal_axis] += shift
    # note: if this needs to be generalized beyond absorber, one would probably
    # slightly adjust the code below regarding grid_shift
    return obj.updated_copy(center=tuple(new_center), grid_shift=0)
