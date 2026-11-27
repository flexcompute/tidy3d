"""Field checks of Tidy3D monitors that run a core rule."""

from __future__ import annotations

from flexcompute.em.monitor.validation import validate_num_modes

from tidy3d.log import log


def warn_num_modes(num_modes: int | str) -> None:
    """Log the warning of rule ``validate_num_modes`` for the ``mode_spec`` field of a monitor."""
    # A thin field check for field order: the monitor facade does not run this rule, so the
    # warning logs here, in field order, as the replaced field validator logged it.
    for diagnostic in validate_num_modes(num_modes):
        log.warning(diagnostic.message, custom_loc=list(diagnostic.path))
