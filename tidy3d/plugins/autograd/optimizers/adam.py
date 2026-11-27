"""Adam optimizer for use with tidy3d autograd.

Mirrors the `optax <https://optax.readthedocs.io>`_ API:

* ``optimizer.init(params)`` → state
* ``optimizer.update(grads, state, params)`` → (updates, new_state)
* ``apply_updates(params, updates)`` → new_params

Supports parameters as either a single ``np.ndarray`` or a ``dict`` mapping
string keys to ``np.ndarray`` / scalar values (pytree-style).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pydantic import Field, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.plugins.autograd.safe_update import Params, _tree_map

if TYPE_CHECKING:
    from typing import TypeAlias

AdamState: TypeAlias = dict[str, Params | int]


class Adam(Tidy3dBaseModel):
    """Adam optimizer (optax-compatible interface).

    Supports parameters as a single ``np.ndarray`` or a ``dict`` mapping
    string keys to arrays/scalars.

    Parameters
    ----------
    learning_rate : float
        Step size for the parameter updates.
    beta1 : float = 0.9
        Exponential decay rate for the first moment estimate.
    beta2 : float = 0.999
        Exponential decay rate for the second moment estimate.
    eps : float = 1e-8
        Small constant for numerical stability.

    Example
    -------
    >>> opt = adam(learning_rate=0.01)  # doctest: +SKIP
    >>> state = opt.init(params)  # doctest: +SKIP
    >>> for step in range(100):  # doctest: +SKIP
    ...     val, grad = value_and_grad(obj_fn)(params)
    ...     updates, state = opt.update(grad, state, params)
    ...     params = apply_updates(params, updates)
    """

    learning_rate: PositiveFloat = Field(
        title="Learning Rate",
        description="Step size for the parameter updates.",
    )

    beta1: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        title="Beta 1",
        description="Exponential decay rate for the first moment estimate.",
    )

    beta2: float = Field(
        default=0.999,
        ge=0.0,
        le=1.0,
        title="Beta 2",
        description="Exponential decay rate for the second moment estimate.",
    )

    eps: PositiveFloat = Field(
        default=1e-8,
        title="Epsilon",
        description="Small constant for numerical stability.",
    )

    def init(self, params: Params) -> AdamState:
        """Create the initial optimizer state.

        Parameters
        ----------
        params : np.ndarray or dict
            Initial parameters (array or dict of arrays), used to determine the
            shape of moment estimates.

        Returns
        -------
        dict
            Initial optimizer state with keys ``"m"``, ``"v"``, and ``"t"``.
        """
        return {
            "m": _tree_map(np.zeros_like, params),
            "v": _tree_map(np.zeros_like, params),
            "t": 0,
        }

    def update(
        self, grads: Params, state: AdamState, params: Params | None = None
    ) -> tuple[Params, AdamState]:
        """Compute parameter updates from gradients (optax-compatible).

        Parameters
        ----------
        grads : np.ndarray or dict
            Gradient of the objective with respect to parameters.
        state : dict
            Current optimizer state.
        params : np.ndarray or dict, optional
            Current parameters (unused by Adam, accepted for API compatibility).

        Returns
        -------
        tuple
            ``(updates, new_state)`` where ``updates`` is the additive delta
            to apply via :func:`apply_updates`.
        """
        m = state["m"]
        v = state["v"]
        t = int(state["t"]) + 1

        b1, b2, lr, eps = self.beta1, self.beta2, self.learning_rate, self.eps
        b1_corr = 1 - b1**t
        b2_corr = 1 - b2**t

        m = _tree_map(lambda m_i, g_i: b1 * np.asarray(m_i) + (1 - b1) * g_i, m, grads)
        v = _tree_map(lambda v_i, g_i: b2 * np.asarray(v_i) + (1 - b2) * g_i**2, v, grads)

        updates = _tree_map(
            lambda m_i, v_i: -lr * (m_i / b1_corr) / (np.sqrt(v_i / b2_corr) + eps),
            m,
            v,
        )

        new_state = {"m": m, "v": v, "t": t}
        return updates, new_state


def adam(learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> Adam:
    """Create an Adam optimizer (convenience factory, mirrors ``optax.adam``).

    Parameters
    ----------
    learning_rate : float
        Step size for the parameter updates.
    beta1 : float = 0.9
        Exponential decay rate for the first moment estimate.
    beta2 : float = 0.999
        Exponential decay rate for the second moment estimate.
    eps : float = 1e-8
        Small constant for numerical stability.

    Returns
    -------
    Adam
        Configured Adam optimizer instance.
    """
    return Adam(learning_rate=learning_rate, beta1=beta1, beta2=beta2, eps=eps)


def apply_updates(params: Params, updates: Params) -> Params:
    """Apply additive updates to parameters (mirrors ``optax.apply_updates``).

    Parameters
    ----------
    params : np.ndarray or dict
        Current parameters.
    updates : np.ndarray or dict
        Additive updates (as returned by ``optimizer.update()``).

    Returns
    -------
    np.ndarray or dict
        Updated parameters (``params + updates``).
    """
    return _tree_map(lambda p, u: p + u, params, updates)
