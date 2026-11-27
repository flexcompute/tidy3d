"""Compatibility layer for handling differences between package versions."""

from __future__ import annotations

try:
    from xarray.structure import alignment
except ImportError:
    from xarray.core import alignment

from numpy import trapezoid as np_trapezoid

try:
    from typing import Self, TypeAlias  # Python >= 3.11
except ImportError:  # Python <3.11
    from typing import TypeAlias

    from typing_extensions import Self


__all__ = ["Self", "TypeAlias", "alignment", "np_trapezoid"]
