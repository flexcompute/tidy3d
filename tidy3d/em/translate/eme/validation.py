"""Pre-upload validation of a Tidy3D ``EMESimulation``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flexcompute.solver.eme.schema.validation_schema import (
    EMESimulationValidationContext,
)
from flexcompute.solver.eme.validation import validate_context_rules

from tidy3d.config import config
from tidy3d.em.translate.components import present_with_context

if TYPE_CHECKING:
    from tidy3d.components.eme.simulation import EMESimulation


def validate_pre_upload(sim: EMESimulation) -> None:
    """Run the EME checks that apply only before an upload and present what they report.

    The first checks that the finalized simulation builds. Construction ran the other checks.
    ``config.simulation.skip_size_checks`` turns off the four
    size checks: the sweep spec, the frequency and sampling point counts, the monitor storage and
    the mode plane size.
    """
    context = EMESimulationValidationContext(skip_size_checks=config.simulation.skip_size_checks)
    present_with_context(sim, lambda schema: validate_context_rules(schema, context=context))
