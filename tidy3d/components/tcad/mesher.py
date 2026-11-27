from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field, ValidationError

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.medium.protected import (
    PROTECTED_MESH_MONITOR_ERROR,
    has_protected_media,
    validate_protected_heat_charge_assets,
)
from tidy3d.components.tcad.monitors.mesh import VolumeMeshMonitor
from tidy3d.components.tcad.simulation.heat_charge import HeatChargeSimulation, TCADAnalysisTypes

if TYPE_CHECKING:
    from tidy3d.compat import Self


class VolumeMesher(Tidy3dBaseModel):
    """Specification for a standalone volume mesher."""

    simulation: HeatChargeSimulation = Field(
        title="Simulation",
        description="HeatCharge simulation instance for the mesh specification.",
    )

    monitors: tuple[VolumeMeshMonitor, ...] = Field(
        default=(),
        title="Monitors",
        description="List of monitors to be used for the mesher.",
    )

    def _get_simulation_types(self) -> list[TCADAnalysisTypes]:
        return [TCADAnalysisTypes.MESH]

    def validate_pre_upload(self: Self) -> None:
        """Validate the VolumeMesher before uploading to the cloud.

        A simulation with protected doping is meshed from the real doping, so its mesh is not
        shown and the mesher takes no monitors.
        """
        try:
            validate_protected_heat_charge_assets(self.simulation)
        except ValidationError as error:
            detail = error.errors()[0]
            self._raise_validation_error_at_loc(
                detail["msg"], "simulation", *detail["loc"], log_error=False
            )
        if self.monitors and has_protected_media(self.simulation):
            self._raise_validation_error_at_loc(PROTECTED_MESH_MONITOR_ERROR, "monitors")
