"""Utilities for plotting media."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import AbstractMedium

if TYPE_CHECKING:
    from tidy3d.components.types import Ax


def plot_elements_nk(elements: dict[str, AbstractMedium], freqs: float, ax: Ax) -> Ax:
    """Plot n, k of each diagonal medium element as a function of frequency."""
    freqs = np.array(freqs)
    freqs_thz = freqs / 1e12

    for label, medium_component in elements.items():
        eps_complex = medium_component.eps_model(freqs)
        n, k = AbstractMedium.eps_complex_to_nk(eps_complex)
        ax.plot(freqs_thz, n, label=f"n, eps_{label}")
        ax.plot(freqs_thz, k, label=f"k, eps_{label}")

    ax.set_xlabel("frequency (THz)")
    ax.set_title("medium dispersion")
    ax.legend()
    ax.set_aspect("auto")
    return ax
