"""Layer-refinement properties helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import LayerRefinementSpec


def length_axis(self: LayerRefinementSpec) -> float:
    """Gets the thickness of the layer."""
    return self.size[self.axis]


def center_axis(self: LayerRefinementSpec) -> float:
    """Gets the position of the center of the layer along the layer dimension."""
    return self.center[self.axis]
