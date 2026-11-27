from __future__ import annotations

from typing import TYPE_CHECKING, Any

import autograd.numpy as anp
import numpy as np
from autograd.extend import defjvp, defvjp, primitive
from autograd.numpy.numpy_jvps import broadcast
from autograd.numpy.numpy_vjps import unbroadcast_f
from flexcompute.data._autograd.functions import interpn

if TYPE_CHECKING:
    from numpy.typing import NDArray


def trapz(y: NDArray, x: NDArray = None, dx: float = 1.0, axis: int = -1) -> float:
    """
    Integrate along the given axis using the composite trapezoidal rule.

    Parameters
    ----------
    y : np.ndarray
        Input array to integrate.
    x : np.ndarray = None
        The sample points corresponding to the y values. If None, the sample points are assumed to be evenly spaced
        with spacing `dx`.
    dx : float = 1.0
        The spacing between sample points when `x` is None. Default is 1.0.
    axis : int = -1
        The axis along which to integrate. Default is the last axis.

    Returns
    -------
    float
        Definite integral as approximated by the trapezoidal rule.
    """
    if x is None:
        d = dx
    elif x.ndim == 1:
        d = np.diff(x)
        shape = [1] * y.ndim
        shape[axis] = d.shape[0]
        d = np.reshape(d, shape)
    else:
        d = np.diff(x, axis=axis)

    slice1 = [slice(None)] * y.ndim
    slice2 = [slice(None)] * y.ndim
    slice1[axis] = slice(1, None)
    slice2[axis] = slice(None, -1)

    return anp.sum((y[tuple(slice1)] + y[tuple(slice2)]) * d / 2, axis=axis)


@primitive
def _add_at(x: NDArray, indices_x: tuple, y: NDArray) -> NDArray:
    """
    Add values to specified indices of an array.

    Autograd requires that arguments to primitives are passed in positionally.
    ``add_at`` is the public-facing wrapper for this function,
    which allows keyword arguments in case users pass in kwargs.
    """
    out = np.copy(x)  # Copy to preserve 'x' for gradient computation
    out[tuple(indices_x)] += y
    return out


defvjp(
    _add_at,
    lambda ans, x, indices_x, y: unbroadcast_f(x, lambda g: g),
    lambda ans, x, indices_x, y: lambda g: g[tuple(indices_x)],
    argnums=(0, 2),
)

defjvp(
    _add_at,
    lambda g, ans, x, indices_x, y: broadcast(g, ans),
    lambda g, ans, x, indices_x, y: _add_at(anp.zeros_like(ans), indices_x, g),
    argnums=(0, 2),
)


def add_at(x: NDArray, indices_x: tuple, y: NDArray) -> NDArray:
    """
    Add values to specified indices of an array.

    This function creates a copy of the input array `x`, adds the values from `y` to the specified
    indices `indices_x`, and returns the modified array.

    Parameters
    ----------
    x : np.ndarray
        Input array to which values will be added.
    indices_x : tuple
        Indices of `x` where values from `y` will be added.
    y : np.ndarray
        Values to add to the specified indices of `x`.

    Returns
    -------
    np.ndarray
        The modified array with values added at the specified indices.
    """
    return _add_at(x, indices_x, y)


@primitive
def _straight_through_clip(x: NDArray, a_min: Any, a_max: Any) -> NDArray:
    """Passthrough clip can be used to preserve gradients at the endpoints of the clip range where
    there is a discontinuity in the derivative. This is useful when values are at the endpoints but may
    have a gradient away from the boundary or in cases where numerical precision causes a function that is
    typically bounded by the clip bounds to produce a value just outside the bounds. In the forward pass,
    this runs the standard clip."""
    return anp.clip(x, a_min=a_min, a_max=a_max)


def _straight_through_clip_vjp(ans: Any, x: NDArray, a_min: Any, a_max: Any) -> NDArray:
    """Preserve original gradient information in the backward pass up until a tolerance beyond the clip bounds."""
    tolerance = 1e-5
    mask = (x >= a_min - tolerance) & (x <= a_max + tolerance)
    return lambda g: g * mask


defvjp(_straight_through_clip, _straight_through_clip_vjp)

__all__ = [
    "add_at",
    "interpn",
    "trapz",
]
