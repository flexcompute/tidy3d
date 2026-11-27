"""Pre-upload validation of a Tidy3D ``ModeSimulation``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flexcompute.core.validation import ValidationReport
from flexcompute.em.material.medium.validation import (
    validate_nested_protected_payload_bindings,
)
from flexcompute.solver.mode.schema.validation_schema import (
    ModeSolverValidationContext,
)
from flexcompute.solver.mode.validation import validate_context_rules

from tidy3d.config import config
from tidy3d.em.translate.components import present_with_context

if TYPE_CHECKING:
    from tidy3d.components.mode.simulation import ModeSimulation


def validate_protected_payload_bindings(sim: ModeSimulation) -> None:
    """Require every protected optical reference of the simulation to match its payload.

    Mode has no pre-upload context rules yet, so this calls the helper that the FDTD context
    rule uses. A reference checks itself when it is built, but a copy made without validation
    or a change to the surrogate or its ``attrs`` afterwards breaks the binding.
    """
    present_with_context(
        sim,
        lambda schema: ValidationReport(
            diagnostics=validate_nested_protected_payload_bindings(schema)
        ),
    )


def validate_pre_upload(sim: ModeSimulation) -> None:
    """Run the mode simulation checks that apply only before an upload and present what they
    report, from one translation.

    The finalized simulation must build, then the mode solver's pre-upload rules run on the mode
    solver it builds. ``config.simulation.skip_size_checks`` turns off the check that caps the
    size of the mode fields.
    """
    context = ModeSolverValidationContext(skip_size_checks=config.simulation.skip_size_checks)
    present_with_context(sim, lambda schema: validate_context_rules(schema, context=context))
