"""Grid-spec localization. Core localizes; this forwards to it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tidy3d.em.translate.components import from_schema
from tidy3d.em.translate.grid import at_core, core_box

if TYPE_CHECKING:
    from tidy3d.compat import Self
    from tidy3d.components.geometry.base import Box

    from .model import GridSpec


@at_core
def _localized_copy(self: GridSpec, region: Box) -> Self:
    """Return a copy with meshing entities localized to ``region``.

    Structures that don't intersect the region are removed or trimmed.
    For axis-specific entities (snapping points, mesh-override ``dl``),
    each axis is filtered independently against ``region.bounds``.

    Parameters
    ----------
    region : :class:`.Box`
        Requested localization region.
    """
    core = self._core_schema
    localized = core._localized_copy(region=core_box(region))
    return self if localized is core else from_schema(localized)
