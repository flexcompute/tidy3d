"""Defines the dimensions of the parameter sweep and their properties."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import Field, PositiveInt, field_validator

from tidy3d._runtime import always_validate
from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.log import log

if TYPE_CHECKING:
    from numpy.typing import NDArray


class Parameter(Tidy3dBaseModel, ABC):
    """Specification for a single variable / dimension in a design problem."""

    name: str = Field(
        title="Name",
        description="Unique name for the variable. Used as a key into the parameter sweep results.",
    )

    values: tuple[Any, ...] | None = Field(
        default=None,
        title="Custom Values",
        description="If specified, the parameter scan uses these values for grid search methods.",
    )

    @field_validator("values")
    @classmethod
    def _values_unique(cls, val: tuple[Any, ...] | None) -> tuple[Any, ...] | None:
        """Supplied unique values."""
        if (val is not None) and (len(set(val)) != len(val)):
            raise ValueError("Supplied 'values' were not unique.")
        return val

    def sample_grid(self) -> list[Any]:
        """Sample design variable on grid, checking for custom values."""
        if self.values is not None:
            return list(self.values)
        return self._sample_grid()

    @abstractmethod
    def sample_random(self, num_samples: int) -> list[Any]:
        """Sample this design variable randomly 'num_samples' times."""

    @abstractmethod
    def _sample_grid(self) -> list[Any]:
        """Sample this design variable on a grid."""

    @abstractmethod
    def select_from_01(self, pts_01: NDArray[np.floating]) -> list[Any]:
        """Select values given a set of points between 0, 1."""

    @abstractmethod
    def sample_first(self) -> Any:
        """Output the first allowed sample."""


class ParameterNumeric(Parameter, ABC):
    """A variable with numeric values."""

    span: tuple[float | int, float | int] = Field(
        title="Span",
        description="(min, max) range within which are allowed values for the variable. Is inclusive of max value.",
    )

    @field_validator("span")
    @classmethod
    def _span_valid(cls, val: tuple[float | int, float | int]) -> tuple[float | int, float | int]:
        """Span min <= span max."""
        span_min, span_max = val
        if span_min > span_max:
            raise ValueError(
                f"Given invalid span '{val}'. The 1st value can't be greater than the 2nd value."
            )
        return val

    @property
    def span_size(self) -> float:
        """Size of the span of this numeric variable."""
        span_min = min(self.span)
        span_max = max(self.span)
        return span_max - span_min

    def sample_first(self) -> float | int:
        """Output the first allowed sample."""
        return self.span[0]


class ParameterFloat(ParameterNumeric):
    """Parameter containing floats.

    Example
    -------
    >>> import tidy3d.plugins.design as tdd
    >>> var = tdd.ParameterFloat(name="x", num_points=10, span=(1, 2.5))
    """

    num_points: PositiveInt | None = Field(
        default=None,
        title="Number of Points",
        description="Number of uniform sampling points for this variable. "
        "Used by grid-style methods such as 'MethodGrid' and 'MethodZip' when 'values' is not provided. ",
    )

    @field_validator("span")
    @classmethod
    @always_validate
    def _span_is_float(cls, val: tuple[float | int, float | int]) -> tuple[float, float]:
        """Make sure the span contains floats."""
        low, high = val
        return float(low), float(high)

    def sample_random(self, num_samples: int) -> list[float]:
        """Sample this design variable randomly 'num_samples' times."""
        low, high = self.span
        return np.random.uniform(low=low, high=high, size=num_samples).tolist()

    def _sample_grid(self) -> list[float]:
        """Sample this design variable on a grid."""
        if self.num_points is None:
            raise ValueError("'ParameterFloat' sampled on a grid must have '.num_points' defined.")
        low, high = self.span
        return np.linspace(low, high, self.num_points).tolist()

    def select_from_01(self, pts_01: NDArray[np.floating]) -> list[float]:
        """Select values given a set of points between 0, 1."""
        return (min(self.span) + pts_01 * self.span_size).tolist()


class ParameterInt(ParameterNumeric):
    """Parameter containing integers.


    Example
    -------
    >>> import tidy3d.plugins.design as tdd
    >>> var = tdd.ParameterInt(name="x", span=(1, 4))
    """

    span: tuple[int, int] = Field(
        title="Span",
        description="``(min, max)`` range within which are allowed values for the variable. "
        "The ``min`` value is inclusive and the ``max`` value is exclusive. In other words, "
        "a grid search over this variable will iterate over ``np.arange(min, max)``.",
    )

    @field_validator("span")
    @classmethod
    @always_validate
    def _span_is_int(cls, val: tuple[float | int, float | int]) -> tuple[int, int]:
        """Convert integer endpoints and reject empty integer spans."""
        low, high = (int(value) for value in val)
        if low >= high:
            raise ValueError(
                "'ParameterInt.span' min must be less than max because max is exclusive. "
                "For a single integer n, use span=(n, n + 1)."
            )
        if high == low + 1:
            log.warning(
                f"'ParameterInt.span={low, high}' contains only the integer {low} because the "
                "upper bound is exclusive. Sampling this span keeps the parameter fixed. "
                "Confirm this is intended, or increase the upper bound to allow more integer values.",
                log_once=True,
            )
        return low, high

    def sample_random(self, num_samples: int) -> list[int]:
        """Sample this design variable randomly 'num_samples' times."""
        low, high = self.span
        return np.random.randint(low=low, high=high, size=num_samples).tolist()

    def _sample_grid(self) -> list[float]:
        """Sample this design variable on a grid."""
        low, high = self.span
        return np.arange(low, high).tolist()

    def select_from_01(self, pts_01: NDArray[np.floating]) -> list[int]:
        """Select values given a set of points between 0, 1."""
        pts_continuous = min(self.span) + pts_01 * self.span_size
        return np.floor(pts_continuous).astype(int).tolist()


class ParameterAny(Parameter):
    """Parameter containing a set of of anything.

    Example
    -------
    >>> import tidy3d.plugins.design as tdd
    >>> var = tdd.ParameterAny(name="x", allowed_values=("a", "b", "c"))
    """

    allowed_values: tuple[Any, ...] = Field(
        title="Allowed Values",
        description="The discrete set of values that this variable can take on.",
    )

    @field_validator("allowed_values")
    @classmethod
    def _given_any_allowed_values(cls, val: tuple[Any, ...]) -> tuple[Any, ...]:
        """Need at least one allowed value."""
        if not len(val):
            raise ValueError("Given empty tuple of allowed values. Must have at least one.")
        return val

    @field_validator("allowed_values")
    @classmethod
    def _no_duplicate_allowed_values(cls, val: tuple[Any, ...]) -> tuple[Any, ...]:
        """No duplicates in allowed_values."""
        if len(val) != len(set(val)):
            raise ValueError("'allowed_values' has duplicate entries, must be unique.")
        return val

    def sample_random(self, num_samples: int) -> list[Any]:
        """Sample this design variable randomly 'num_samples' times."""
        indices = np.random.choice(len(self.allowed_values), size=num_samples)
        return [self.allowed_values[index] for index in indices]

    def _sample_grid(self) -> list[Any]:
        """Sample this design variable uniformly, ie just take all allowed values."""
        return list(self.allowed_values)

    def select_from_01(self, pts_01: NDArray[np.floating]) -> list[Any]:
        """Select values given a set of points between 0, 1."""
        pts_continuous = pts_01 * len(self.allowed_values)
        indices = np.floor(pts_continuous).astype(int)
        return [self.allowed_values[index] for index in indices]

    def sample_first(self) -> Any:
        """Output the first allowed sample."""
        return self.allowed_values[0]


ParameterType = ParameterInt | ParameterFloat | ParameterAny
