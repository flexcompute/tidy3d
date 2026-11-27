"""Thermal System simulation translation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from flexcompute.em.schema.tidy3d.exceptions import (
    SetupError as _SchemaSetupError,
)
from flexcompute.solver.thermal_system.schema.thermal_system import (
    ThermalSystemSimulation as ThermalSystemSimulationTaskInput,
)

from tidy3d.em.translate.base import dump_for_public, dump_for_schema
from tidy3d.exceptions import SetupError

if TYPE_CHECKING:
    from tidy3d.components.grid.grid import Grid


def from_task(sim: Any) -> ThermalSystemSimulationTaskInput:
    """Convert a public :class:`.ThermalSystemSimulation` to the schema model."""

    return ThermalSystemSimulationTaskInput.model_validate(
        dump_for_schema(sim, type_name="ThermalSystemSimulation")
    )


def to_task(sim: Any) -> Any:
    """Convert a schema Thermal System simulation to the public Tidy3D model."""

    from tidy3d.components.thermal_system.simulation import ThermalSystemSimulation

    return ThermalSystemSimulation.model_validate(
        dump_for_public(sim, type_name="ThermalSystemSimulation")
    )


def grids(sim: Any) -> tuple[Grid, ...]:
    """The grids the schema model of a public :class:`.ThermalSystemSimulation` generates, as
    public :class:`.Grid` objects; a grid that cannot be generated raises the public ``SetupError``."""

    from tidy3d.components.grid.grid import Coords, Grid

    try:
        schema_grids = from_task(sim).grids
    except _SchemaSetupError as exc:
        raise SetupError(str(exc)) from None
    return tuple(Grid(boundaries=Coords(**grid.boundaries.to_dict)) for grid in schema_grids)
