"""Base one-dimensional grid specification."""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Any

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.em.translate.grid import at_core, core_arguments, core_schema
from tidy3d.em.translate.map import COMPONENT_SCOPES

if TYPE_CHECKING:
    import numpy as np
    from pydantic import NonNegativeInt, PositiveFloat

    from tidy3d.components.grid.grid import Coords1D
    from tidy3d.components.structure import Structure, StructureType
    from tidy3d.components.types import Axis, CoordinateOptional, Symmetry


class GridSpec1d(Tidy3dBaseModel, ABC):
    """Abstract base class, defines 1D grid generation specifications."""

    _core_schema = core_schema

    def __init__(self, **kwargs: Any) -> None:
        # The abstract roots register no core schema in ``map.py``, so they cannot build a grid.
        key = f"{type(self).__module__}:{type(self).__name__}"
        if key in COMPONENT_SCOPES and COMPONENT_SCOPES[key] is None:
            raise TypeError(f"Can't instantiate abstract class '{type(self).__name__}'.")
        super().__init__(**kwargs)

    @at_core
    @core_arguments
    def make_coords(
        self,
        axis: Axis,
        structures: list[StructureType],
        symmetry: tuple[Symmetry, Symmetry, Symmetry],
        periodic: bool,
        wavelength: PositiveFloat,
        num_pml_layers: tuple[NonNegativeInt, NonNegativeInt],
        snapping_points: tuple[CoordinateOptional, ...],
        parse_structures_interval_coords: np.ndarray = None,
        parse_structures_max_dl_list: np.ndarray = None,
    ) -> Coords1D:
        """Generate 1D coords to be used as grid boundaries, based on simulation parameters.
        Symmetry, and PML layers will be treated here.

        Parameters
        ----------
        axis : Axis
            Axis of this direction.
        structures : list[StructureType]
            List of structures present in simulation, the first one being the simulation domain.
        symmetry : tuple[Symmetry, Symmetry, Symmetry]
            Reflection symmetry across a plane bisecting the simulation domain
            normal to each of the three axes.
        periodic : bool
            Apply periodic boundary condition or not.
            Only relevant for autogrids.
        wavelength : float
            Free-space wavelength.
        num_pml_layers : tuple[int, int]
            number of layers in the absorber + and - direction along one dimension.
        snapping_points : tuple[CoordinateOptional, ...]
            A set of points that enforce grid boundaries to pass through them.
        parse_structures_interval_coords : np.ndarray, optional
            If not None, pre-computed interval coordinates from parsing structures.
        parse_structures_max_dl_list : np.ndarray, optional
            If not None, pre-computed maximum grid spacing list from parsing structures.

        Returns
        -------
        :class:`.Coords1D`:
            1D coords to be used as grid boundaries.
        """
        return self._core_schema.make_coords(
            axis=axis,
            structures=structures,
            symmetry=symmetry,
            periodic=periodic,
            wavelength=wavelength,
            num_pml_layers=num_pml_layers,
            snapping_points=snapping_points,
            parse_structures_interval_coords=parse_structures_interval_coords,
            parse_structures_max_dl_list=parse_structures_max_dl_list,
        )

    @at_core
    @core_arguments
    def estimated_min_dl(
        self, wavelength: float, structure_list: list[Structure], sim_size: tuple[float, 3]
    ) -> float:
        """Estimated minimal grid size along the axis. The actual minimal grid size from mesher
        might be smaller.

        Parameters
        ----------
        wavelength : float
            Wavelength to use for the step size and for dispersive media epsilon.
        structure_list : list[Structure]
            List of structures present in the simulation.
        sim_size : tuple[float, 3]
            Simulation domain size.

        Returns
        -------
        float
            Estimated minimal grid size from grid specification.
        """
        return self._core_schema.estimated_min_dl(
            wavelength=wavelength,
            structure_list=structure_list,
            sim_size=sim_size,
        )
