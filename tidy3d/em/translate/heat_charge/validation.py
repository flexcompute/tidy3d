"""Pre-upload validation of a Tidy3D ``HeatChargeSimulation``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flexcompute.solver.heat_charge.schema.validation_schema import (
    HeatChargeValidationContext,
)
from flexcompute.solver.heat_charge.validation import validate_context_rules

from tidy3d.em.translate.components import present_with_context

if TYPE_CHECKING:
    from tidy3d.components.tcad.simulation.heat_charge import HeatChargeSimulation


def validate_pre_upload(sim: HeatChargeSimulation) -> None:
    """Run the heat-charge checks that read the pre-upload context and present what they report.

    Construction ran the other checks.
    """
    context = HeatChargeValidationContext(pre_upload=True)
    present_with_context(sim, lambda schema: validate_context_rules(schema, context=context))
