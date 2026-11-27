"""Source medium lookup for ``Simulation``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from flexcompute.em.material.medium.comparison import optical_medium_key

from tidy3d.components.structure import Structure

if TYPE_CHECKING:
    from tidy3d.components.medium import AbstractMedium
    from tidy3d.components.source.field import PlaneWave


def _source_medium(self: Any, source: PlaneWave) -> AbstractMedium | None:
    """Return a representative medium intersecting a homogeneous plane-wave source."""
    mediums = self.scene.intersecting_media(source, self.structures)
    if len({optical_medium_key(Structure._get_optical_medium(medium)) for medium in mediums}) > 1:
        return None
    return mediums.pop() if mediums else self.medium
