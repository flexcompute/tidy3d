"""Thermal System simulation result-data translation."""

from __future__ import annotations

from typing import Any

from flexcompute.solver.thermal_system.schema.data import (
    ThermalSystemSimulationData as ThermalSystemSimulationDataOutput,
)

from tidy3d.em.translate.base import (
    dump_data_for_public,
    dump_data_for_schema,
    validate_public_data,
)


def from_data(data: Any) -> ThermalSystemSimulationDataOutput:
    """Convert public :class:`.ThermalSystemSimulationData` to the schema model."""

    return ThermalSystemSimulationDataOutput.model_validate(dump_data_for_schema(data))


def to_data(data: Any) -> Any:
    """Convert schema Thermal System simulation data to the public Tidy3D model."""

    from tidy3d.components.thermal_system.data import ThermalSystemSimulationData

    return validate_public_data(ThermalSystemSimulationData, dump_data_for_public(data))
