"""Grid generation of a grid spec. Core builds the grid; these forward to it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tidy3d.em.translate.grid import at_core, core_arguments

if TYPE_CHECKING:
    from pydantic import NonNegativeInt

    from tidy3d.components.grid.grid import Grid
    from tidy3d.components.lumped_element import LumpedElementType
    from tidy3d.components.source.utils import SourceType
    from tidy3d.components.structure import MeshOverrideStructure, Structure
    from tidy3d.components.types import CoordinateOptional, PriorityMode, Symmetry

    from .model import GridSpec


@at_core
@core_arguments
def get_wavelength(self: GridSpec, sources: list[SourceType]) -> float:
    """Get wavelength for automatic mesh generation if needed."""
    return self._core_schema.get_wavelength(sources)


@at_core
@core_arguments
def make_grid(
    self: GridSpec,
    structures: list[Structure],
    symmetry: tuple[Symmetry, Symmetry, Symmetry],
    periodic: tuple[bool, bool, bool],
    sources: list[SourceType],
    num_pml_layers: list[tuple[NonNegativeInt, NonNegativeInt]],
    lumped_elements: list[LumpedElementType] = (),
    internal_override_structures: list[MeshOverrideStructure] | None = None,
    internal_snapping_points: list[CoordinateOptional] | None = None,
    boundary_types: tuple[tuple[str, str], tuple[str, str], tuple[str, str]] = [
        [None, None],
        [None, None],
        [None, None],
    ],
    structure_priority_mode: PriorityMode = "equal",
) -> Grid:
    """Make the entire simulation grid based on some simulation parameters.

    Parameters
    ----------
    structures : list[Structure]
        List of structures present in the simulation. The first structure must be the
        simulation geometry with the simulation background medium.
    symmetry : tuple[Symmetry, Symmetry, Symmetry]
        Reflection symmetry across a plane bisecting the simulation domain
        normal to each of the three axes.
    periodic: tuple[bool, bool, bool]
        Apply periodic boundary condition or not along each of the dimensions.
        Only relevant for autogrids.
    sources : list[SourceType]
        List of sources.
    num_pml_layers : list[tuple[float, float]]
        List containing the number of absorber layers in - and + boundaries.
    lumped_elements : list[LumpedElementType]
        List of lumped elements.
    internal_override_structures : list[MeshOverrideStructure]
        If ``None``, recomputes internal override structures.
    internal_snapping_points : list[CoordinateOptional]
        If ``None``, recomputes internal snapping points.
    boundary_types : tuple[tuple[str, str], tuple[str, str], tuple[str, str]] = [[None, None], [None, None], [None, None]]
        Type of boundary conditions along each dimension: "pec/pmc", "periodic", or
        None for any other. This is relevant only for gap meshing.
    structure_priority_mode : PriorityMode
        Structure priority setting.

    Returns
    -------
    Grid:
        Entire simulation grid.
    """
    self._warn_traced_override_structures()
    return self._core_schema.make_grid(
        structures=structures,
        symmetry=symmetry,
        periodic=periodic,
        sources=sources,
        num_pml_layers=num_pml_layers,
        lumped_elements=lumped_elements,
        internal_override_structures=internal_override_structures,
        internal_snapping_points=internal_snapping_points,
        boundary_types=boundary_types,
        structure_priority_mode=structure_priority_mode,
    )
