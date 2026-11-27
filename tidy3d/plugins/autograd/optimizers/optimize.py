"""The ``optimize`` convenience loop for the autograd optimizers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tidy3d.plugins.autograd.differential_operators import value_and_grad
from tidy3d.plugins.autograd.safe_update import SafeUpdate, SafeUpdateResult, _tree_map

from .adam import apply_updates
from .base import OPTIMIZE_DIRECTIONS, _clip_params, _grad_norm

if TYPE_CHECKING:
    from tidy3d.plugins.autograd.safe_update import Params

    from .adam import Adam, AdamState
    from .base import Bounds, ObjectiveFn, OptimizeCallback, OptimizeDirection, OptimizeHistory


def _call_safe_update(
    safe_update: SafeUpdate, current: Params, proposed: Params
) -> SafeUpdateResult:
    """Call a safe-update strategy and validate its result."""
    safe_result = safe_update(current=current, proposed=proposed)
    if not isinstance(safe_result, SafeUpdateResult):
        raise TypeError(
            f"'safe_update' must return a SafeUpdateResult. Got {type(safe_result).__name__}."
        )
    return safe_result


def optimize(
    objective_fn: ObjectiveFn,
    params0: Params,
    optimizer: Adam,
    num_steps: int,
    *,
    bounds: Bounds | None = None,
    callback: OptimizeCallback | None = None,
    direction: OptimizeDirection = "min",
    safe_update: SafeUpdate | None = None,
) -> tuple[Params, AdamState, OptimizeHistory]:
    """Run a full gradient-descent optimization loop (convenience wrapper).

    This is a thin convenience wrapper around the optax-style stepping API provided by this
    module (no optax dependency required). It is not intended to grow into a full optimization
    framework. For advanced use cases (custom stopping criteria, checkpointing, schedulers,
    and similar controls), use the lower-level ``optimizer.init`` / ``optimizer.update`` /
    ``apply_updates`` interface directly.

    Uses ``autograd.value_and_grad`` to compute gradients of ``objective_fn`` at each step,
    then updates parameters using the provided ``optimizer``.

    Parameters
    ----------
    objective_fn : Callable[[Params], Union[float, np.ndarray]]
        Scalar-valued objective function evaluated on the current parameters.
        It must accept the same parameter structure as ``params0`` and return a
        differentiable scalar (Python ``float`` or scalar ``np.ndarray``) that
        ``autograd.value_and_grad`` can handle.
    params0 : np.ndarray, float, or dict
        Initial parameter values as a single array, a scalar, or a dict of
        arrays/scalars.
    optimizer : Adam
        Optimizer instance that provides ``.init()`` and ``.update()`` methods.
    num_steps : int
        Number of optimization steps to run.
    bounds : tuple or dict, optional
        Parameter bounds applied to the initial parameters, each proposed
        optimizer update, and the parameters returned by ``safe_update``.
        For array params: a ``(lo, hi)`` tuple where ``None`` disables a side.
        For dict params: a ``dict`` mapping parameter keys to ``(lo, hi)`` tuples.
        Keys absent from the dict are left unclipped.
    callback : Optional[Callable[[Params, Params, AdamState, int, Union[float, np.ndarray]], None]]
        If provided, called each step **before** the parameter update as
        ``callback(params, grad, state, step_index, objective_val)``.
        All arguments reflect the pre-update state of the current iterate, and
        ``grad`` / ``objective_val`` are the raw outputs of ``objective_fn``
        before any min/max direction handling. The final (post-loop) params are
        available in the return value.
    direction : {"min", "max"} = "min"
        Optimization direction. ``"min"`` performs gradient descent on
        ``objective_fn``. ``"max"`` performs gradient ascent by negating the
        gradient passed to the optimizer while still recording the raw objective
        values in ``history["objective_fn_val"]``.
    safe_update : SafeUpdate, optional
        Strategy used to validate the bounds-clipped initial parameters before
        the first objective evaluation and to replace each bounds-clipped
        proposal with a constraint-compatible update.

    Returns
    -------
    tuple
        ``(params, state, history)`` where ``history`` is a dict with keys
        ``"objective_fn_val"`` and ``"grad_norm"``, each a list of per-step
        values of the raw objective and raw gradient norm, respectively.
        Strategy metrics are recorded with a ``"safe_update_"`` prefix.
    """
    for attr in ("init", "update"):
        if not callable(getattr(optimizer, attr, None)):
            raise TypeError(
                f"'optimizer' must have a callable '.{attr}()' method. "
                f"Got {type(optimizer).__name__}. "
                f"Use 'from tidy3d.plugins.autograd import adam; adam(learning_rate=...)' to create one."
            )

    if direction not in OPTIMIZE_DIRECTIONS:
        raise ValueError(f"'direction' must be one of {OPTIMIZE_DIRECTIONS}. Got {direction!r}.")
    if safe_update is not None and not isinstance(safe_update, SafeUpdate):
        raise TypeError(
            f"'safe_update' must be a SafeUpdate instance or None. "
            f"Got {type(safe_update).__name__}."
        )

    params = _clip_params(params0, bounds) if bounds is not None else params0
    if safe_update is not None:
        # Validate the starting point before initialization or objective evaluation.
        # Invalid starts raise; ``status`` describes step acceptance, not validity.
        _call_safe_update(safe_update, current=params, proposed=params)

    state = optimizer.init(params)
    val_and_grad_fn = value_and_grad(objective_fn)

    history = {"objective_fn_val": [], "grad_norm": []}

    for step_index in range(num_steps):
        val, grad = val_and_grad_fn(params)

        history["objective_fn_val"].append(float(val))
        history["grad_norm"].append(_grad_norm(grad))

        if callback is not None:
            callback(params, grad, state, step_index, val)

        step_grad = grad if direction == "min" else _tree_map(np.negative, grad)
        updates, state = optimizer.update(step_grad, state, params)
        proposed = apply_updates(params, updates)

        if bounds is not None:
            proposed = _clip_params(proposed, bounds)

        if safe_update is None:
            params = proposed
        else:
            safe_result = _call_safe_update(safe_update, current=params, proposed=proposed)
            params = safe_result.params
            if bounds is not None:
                params = _clip_params(params, bounds)
            for metric_name, metric_value in safe_result.metrics.items():
                history.setdefault(f"safe_update_{metric_name}", []).append(metric_value)

    return params, state, history
