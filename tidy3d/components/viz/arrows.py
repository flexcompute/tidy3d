"""Arrows drawn at a point in the plane, sized when the figure is drawn."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.backend_bases import Event
    from matplotlib.patches import FancyArrowPatch


def plot_arrow(
    ax: Axes,
    position: tuple[float, float],
    direction: tuple[float, float],
    *,
    arrow_style: Any,
    length: float,
    color: Any = None,
    alpha: float | None = None,
    bend_radius: float | None = None,
    both_directions: bool = False,
) -> Axes:
    """Draw an arrow of ``length`` inches from ``position`` along ``direction``.

    The arrow is shaped at the first draw, when the axes' transform is final, so its length
    is in figure inches whatever the data limits. ``bend_radius`` bends it in data units.
    """
    from matplotlib import patches

    # a placeholder size until the draw callback shapes the arrow
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    placeholder = (position[0] + (xmax - xmin) / 10, position[1] + (ymax - ymin) / 10)
    for sign in (1.0, -1.0) if both_directions else (1.0,):
        arrow = patches.FancyArrowPatch(
            position,
            placeholder,
            arrowstyle=arrow_style,
            color=color,
            alpha=alpha,
            zorder=numpy.inf,
        )
        arrow.set_visible(False)  # drawn once it is shaped
        callback = _shape_on_draw(arrow, position, direction, sign, bend_radius, length)
        callback_id = ax.figure.canvas.mpl_connect("draw_event", callback)
        # mpl_connect keeps no reference to the callback
        arrow.set_shape_cb = (callback_id, callback)  # pyrefly: ignore[missing-attribute]
        ax.add_patch(arrow)
    return ax


def _shape_on_draw(
    arrow: FancyArrowPatch,
    position: tuple[float, float],
    direction: tuple[float, float],
    sign: float,
    bend_radius: float | None,
    length: float,
) -> Callable[[Event], None]:
    from matplotlib import patches

    def shape(event: Any) -> None:
        # the shape is set once, so the callback disconnects itself
        event.canvas.mpl_disconnect(arrow.set_shape_cb[0])  # pyrefly: ignore[missing-attribute]
        transform = arrow.axes.transData.transform  # pyrefly: ignore[missing-attribute]
        scale_x = transform((1, 0))[0] - transform((0, 0))[0]
        scale_y = transform((0, 1))[1] - transform((0, 0))[1]
        scale = max(scale_x, scale_y)
        arrow_length = length * event.canvas.figure.get_dpi() / scale
        if bend_radius:
            norm = (direction[0] ** 2 + direction[1] ** 2) ** 0.5
            unit_x, unit_y = direction[0] / norm, direction[1] / norm
            bend_angle = -sign * arrow_length / bend_radius
            t_x = 1 - numpy.cos(bend_angle)
            t_y = numpy.sin(bend_angle)
            v_x = -bend_radius * (unit_x * t_y - unit_y * t_x)
            v_y = -bend_radius * (unit_x * t_x + unit_y * t_y)
            tangent_angle = numpy.arctan2(direction[1], direction[0])
            arrow.set_connectionstyle(
                patches.ConnectionStyle.Angle3(  # pyrefly: ignore[missing-argument]
                    angleA=180 / numpy.pi * tangent_angle,
                    angleB=180 / numpy.pi * (tangent_angle + bend_angle),
                )
            )
        else:
            v_x = sign * arrow_length * direction[0]
            v_y = sign * arrow_length * direction[1]
        arrow.set_positions(position, (position[0] + v_x, position[1] + v_y))
        arrow.set_visible(True)
        arrow.draw(event.renderer)

    return shape
