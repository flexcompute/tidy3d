"""Utilities for plotting microwave components"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from numpy import inf

from tidy3d.components.viz import PathPlotParams

if TYPE_CHECKING:
    from tidy3d.components.types import Ax

""" Constants """
VOLTAGE_COLOR = "red"
CURRENT_COLOR = "blue"
PATH_LINEWIDTH = 2
ARROW_CURRENT = {
    "arrowstyle": "-|>",
    "mutation_scale": 32,
    "linestyle": "",
    "lw": PATH_LINEWIDTH,
    "color": CURRENT_COLOR,
}

plot_params_voltage_path = PathPlotParams(
    alpha=1.0,
    zorder=inf,
    color=VOLTAGE_COLOR,
    linestyle="--",
    linewidth=PATH_LINEWIDTH,
    marker="o",
    markersize=10,
    markeredgecolor=VOLTAGE_COLOR,
    markerfacecolor="white",
)

plot_params_voltage_plus = PathPlotParams(
    alpha=1.0,
    zorder=inf,
    color=VOLTAGE_COLOR,
    marker="+",
    markersize=6,
)

plot_params_voltage_minus = PathPlotParams(
    alpha=1.0,
    zorder=inf,
    color=VOLTAGE_COLOR,
    marker="_",
    markersize=6,
)

plot_params_current_path = PathPlotParams(
    alpha=1.0,
    zorder=inf,
    color=CURRENT_COLOR,
    linestyle="--",
    linewidth=PATH_LINEWIDTH,
    marker="",
)


def plot_voltage_path(
    ax: Ax, xs: Any, ys: Any, plot_markers: bool, path_kwargs: dict[str, Any], flip: bool = False
) -> Ax:
    """Plot a voltage path, marking its first vertex minus and its last vertex plus (or the
    reverse when ``flip``)."""
    plot_kwargs = plot_params_voltage_path.include_kwargs(**path_kwargs).to_kwargs()
    if not plot_markers:
        ax.plot(xs, ys, **{**plot_kwargs, "marker": ""})
        return ax
    ax.plot(xs, ys, markevery=[0, -1], **plot_kwargs)
    end_kwargs = plot_params_voltage_plus.include_kwargs(**path_kwargs).to_kwargs()
    start_kwargs = plot_params_voltage_minus.include_kwargs(**path_kwargs).to_kwargs()
    if flip:
        start_kwargs, end_kwargs = end_kwargs, start_kwargs
    ax.plot(xs[0], ys[0], **start_kwargs)
    ax.plot(xs[-1], ys[-1], **end_kwargs)
    return ax
