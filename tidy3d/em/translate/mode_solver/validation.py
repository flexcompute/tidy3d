"""Pre-upload validation of a Tidy3D ``ModeSolver``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flexcompute.solver.mode.schema.validation_schema import (
    ModeSolverValidationContext,
)
from flexcompute.solver.mode.validation import validate_context_rules

from tidy3d.config import config
from tidy3d.em.translate.components import present_with_context

if TYPE_CHECKING:
    from tidy3d.components.mode.mode_solver import ModeSolver


def validate_pre_upload(solver: ModeSolver) -> None:
    """Run the mode solver checks that apply only before an upload and present what they report.

    Construction ran the other checks. ``config.simulation.skip_size_checks`` turns off the check
    that caps the size of the mode fields.
    """
    context = ModeSolverValidationContext(skip_size_checks=config.simulation.skip_size_checks)
    present_with_context(solver, lambda schema: validate_context_rules(schema, context=context))
