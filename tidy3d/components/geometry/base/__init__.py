"""Base geometry classes.

The implementation is split by responsibility across this package's modules;
this module exports their public names.
"""

from __future__ import annotations

from .abstract_primitives import Centered, Circular, Planar, SimplePlaneIntersection
from .array import GeometryArray
from .box import Box
from .clip_operation import ClipOperation
from .constants import (
    POLY_GRID_SIZE,
)
from .core import (
    _BOX_FACES,
    Geometry,
)
from .geometry_group import GeometryGroup
from .transformed import Transformed

__all__ = [
    "POLY_GRID_SIZE",
    "_BOX_FACES",
    "Box",
    "Centered",
    "Circular",
    "ClipOperation",
    "Geometry",
    "GeometryArray",
    "GeometryGroup",
    "Planar",
    "SimplePlaneIntersection",
    "Transformed",
]
