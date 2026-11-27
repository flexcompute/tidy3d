"""Optimizers for use with tidy3d autograd.

:class:`Adam` mirrors the `optax <https://optax.readthedocs.io>`_ ``init`` / ``update`` /
:func:`apply_updates` interface; :func:`optimize` runs a complete optimization loop.
"""

from __future__ import annotations

from tidy3d.plugins.autograd.safe_update import (
    BacktrackingSafeUpdate,
    BatchedConstraintChecker,
    ConstraintChecker,
    Params,
    SafeUpdate,
    SafeUpdateResult,
    ScalarConstraintChecker,
)

from .adam import Adam, AdamState, adam, apply_updates
from .base import (
    OPTIMIZE_DIRECTIONS,
    Bounds,
    ObjectiveFn,
    ObjectiveValue,
    OptimizeCallback,
    OptimizeDirection,
    OptimizeHistory,
)
from .optimize import optimize

__all__ = [
    "OPTIMIZE_DIRECTIONS",
    "Adam",
    "AdamState",
    "BacktrackingSafeUpdate",
    "BatchedConstraintChecker",
    "Bounds",
    "ConstraintChecker",
    "ObjectiveFn",
    "ObjectiveValue",
    "OptimizeCallback",
    "OptimizeDirection",
    "OptimizeHistory",
    "Params",
    "SafeUpdate",
    "SafeUpdateResult",
    "ScalarConstraintChecker",
    "adam",
    "apply_updates",
    "optimize",
]
