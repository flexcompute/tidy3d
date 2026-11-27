"""Shapely polygons as matplotlib paths, many at a time."""

from __future__ import annotations

from typing import TYPE_CHECKING

import shapely
from numpy import cumsum, diff, flatnonzero, full, split

if TYPE_CHECKING:
    from matplotlib.path import Path
    from numpy.typing import ArrayLike


def polygon_paths(polygons: ArrayLike) -> list[Path]:
    """Constructs one matplotlib path per (non-empty) Shapely polygon in ``polygons``."""
    from matplotlib.path import Path

    if not shapely.get_num_interior_rings(polygons).any():
        # no holes: every path is one ring, which is what a path without codes means; reading the
        # coordinates straight from the polygons avoids copying rings and per-vertex indices
        vertices = shapely.get_coordinates(polygons)
        counts = shapely.get_num_coordinates(polygons)
        if len(counts) and (counts == counts[0]).all():
            return [Path(v) for v in vertices.reshape(len(counts), counts[0], 2)]
        return [Path(v) for v in split(vertices, cumsum(counts)[:-1])]
    rings, ring_polygon = shapely.get_rings(polygons, return_index=True)
    vertices, vertex_ring = shapely.get_coordinates(rings, return_index=True)
    codes = full(len(vertices), Path.LINETO, dtype=Path.code_type)
    codes[flatnonzero(diff(vertex_ring, prepend=-1))] = Path.MOVETO
    cuts = flatnonzero(diff(ring_polygon[vertex_ring])) + 1
    return [Path(v, c) for v, c in zip(split(vertices, cuts), split(codes, cuts))]
