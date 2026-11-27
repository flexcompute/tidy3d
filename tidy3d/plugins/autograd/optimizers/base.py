"""Shared types and helpers for the autograd optimizers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from tidy3d.plugins.autograd.safe_update import Params, _tree_reduce

if TYPE_CHECKING:
    from typing import TypeAlias

Bounds = tuple[float | None, float | None] | dict[str, tuple[float | None, float | None]]
ObjectiveValue: TypeAlias = float | np.ndarray
ObjectiveFn: TypeAlias = Callable[[Params], ObjectiveValue]
OptimizeDirection: TypeAlias = Literal["min", "max"]
OPTIMIZE_DIRECTIONS = list(get_args(OptimizeDirection))
OptimizeHistory: TypeAlias = dict[str, list[float]]
OptimizeCallback: TypeAlias = Callable[[Params, Params, Any, int, ObjectiveValue], None]


def _grad_norm(grad: Params) -> float:
    """Compute the L2 norm of a gradient (array or dict of arrays)."""
    ss = _tree_reduce(lambda x: float(np.sum(np.asarray(x) ** 2)), grad)
    return float(np.sqrt(ss))


def _clip_params(params: Params, bounds: Bounds) -> Params:
    """Clip parameters according to bounds.

    Parameters
    ----------
    params : np.ndarray or dict
        Current parameters.
    bounds : tuple or dict
        For array params: ``(lo, hi)`` tuple where ``None`` means unbounded.
        For dict params: ``dict`` mapping keys to ``(lo, hi)`` tuples.
        Keys missing from ``bounds`` are left unclipped.

    Returns
    -------
    np.ndarray or dict
        Clipped parameters.
    """
    if isinstance(params, dict):
        if isinstance(bounds, dict):
            return {k: np.clip(v, *bounds[k]) if k in bounds else v for k, v in params.items()}
        lo, hi = bounds
        return {k: np.clip(v, lo, hi) for k, v in params.items()}
    lo, hi = bounds
    return np.clip(params, lo, hi)
