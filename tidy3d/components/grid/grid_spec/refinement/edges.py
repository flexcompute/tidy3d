"""Layer-refinement edges helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tidy3d.em.translate.grid import at_core, core_arguments

if TYPE_CHECKING:
    from flexcompute.em.grid.constants import CornersAndConvexity

    from tidy3d.components.structure import MeshOverrideStructure, Structure
    from tidy3d.components.types import CoordinateOptional, Shapely

    from .model import LayerRefinementSpec


@at_core
@core_arguments
def suggested_dl_min(
    self: LayerRefinementSpec,
    grid_size_in_vacuum: float,
    structures: list[Structure],
    sim_bounds: tuple,
    boundary_type: tuple,
    cached_merged_geos: list[tuple[Any, Shapely]] | None = None,
    cached_corners_and_convexity: CornersAndConvexity | None = None,
) -> float:
    """Suggested lower bound of grid step size for this layer.

    Parameters
    ----------
    grid_size_in_vacuum : float
        Grid step size in vaccum.
    structures : list[Structure]
        List of structures present in simulation.
    sim_bounds : tuple
        Bounds of the simulation domain excluding the PML regions, formatted as
        ``(mins, maxs)`` where each is a 3-tuple of coordinates.
    boundary_type : tuple
        Boundary type of the simulation domain.
    cached_merged_geos : Optional[list[tuple[Any, Shapely]]]
        Cached merged geometries. If None, will be computed.
    cached_corners_and_convexity : Optional[tuple[list[ArrayFloat2D], list[ArrayFloat1D]]]
        Cached corners and convexity data. If None, will be computed.

    Returns
    -------
    float
        Suggested lower bound of grid size to resolve most snapping points and
        mesh refinement structures.
    """
    return self._core_schema.suggested_dl_min(
        grid_size_in_vacuum=grid_size_in_vacuum,
        structures=structures,
        sim_bounds=sim_bounds,
        boundary_type=boundary_type,
        cached_merged_geos=cached_merged_geos,
        cached_corners_and_convexity=cached_corners_and_convexity,
    )


@at_core
@core_arguments
def generate_snapping_points(
    self: LayerRefinementSpec,
    structure_list: list[Structure],
    sim_bounds: tuple,
    boundary_type: tuple,
    cached_corners_and_convexity: CornersAndConvexity | None = None,
    cached_merged_geos: list[tuple[Any, Shapely]] | None = None,
) -> list[CoordinateOptional]:
    """generate snapping points for mesh refinement."""
    return self._core_schema.generate_snapping_points(
        structure_list=structure_list,
        sim_bounds=sim_bounds,
        boundary_type=boundary_type,
        cached_corners_and_convexity=cached_corners_and_convexity,
        cached_merged_geos=cached_merged_geos,
    )


@at_core
@core_arguments
def generate_override_structures(
    self: LayerRefinementSpec,
    grid_size_in_vacuum: float,
    structure_list: list[Structure],
    sim_bounds: tuple,
    boundary_type: tuple,
    cached_corners_and_convexity: CornersAndConvexity | None = None,
    cached_merged_geos: list[tuple[Any, Shapely]] | None = None,
) -> list[MeshOverrideStructure]:
    """Generate mesh override structures for mesh refinement."""
    return self._core_schema.generate_override_structures(
        grid_size_in_vacuum=grid_size_in_vacuum,
        structure_list=structure_list,
        sim_bounds=sim_bounds,
        boundary_type=boundary_type,
        cached_corners_and_convexity=cached_corners_and_convexity,
        cached_merged_geos=cached_merged_geos,
    )
