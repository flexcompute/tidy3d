"""Defines various validation functions that get used to ensure inputs are legit"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from flexcompute.core.validation import raise_first_error
from flexcompute.em.data.validation import validate_monitor_fields_present
from flexcompute.em.geometry.validation import validate_size_planar
from flexcompute.em.monitor.validation import MIN_FREQUENCY
from flexcompute.em.monitor.validation import (
    validate_colocated_integration as colocated_integration_rule,
)
from flexcompute.em.monitor.validation import (
    validate_freqs_min as freqs_min_rule,
)
from flexcompute.em.monitor.validation import (
    validate_freqs_not_empty as freqs_not_empty_rule,
)
from numpy.typing import NDArray
from pydantic import field_validator, model_validator

from tidy3d._runtime import always_validate
from tidy3d.em.translate.components import _present
from tidy3d.exceptions import SetupError, ValidationError
from tidy3d.log import log

from .autograd.utils import get_static, hasbox
from .data.registry import DATA_ARRAY_MAP

if TYPE_CHECKING:
    from collections.abc import Callable

    from flexcompute.em.monitor.schema import FieldMonitor as FieldMonitorSchema
    from pydantic import FieldValidationInfo

    from tidy3d.components.data.monitor_data import AbstractFieldData
    from tidy3d.components.types import FreqArray
    from tidy3d.plugins.smatrix import AbstractComponentModeler


T = TypeVar("T")

"""Explanation of Pydantic validators (v2).

    Validators are class methods that validate and coerce model inputs. This module defines
    reusable validator factories that are shared across tidy3d components.

    In Pydantic v2 we use:
    - ``@field_validator("field_name")`` for field-local checks/coercions. It can access
      already-validated fields via ``info.data``, but ``info.data`` only contains fields
      validated earlier, so avoid order-dependent cross-field logic.
    - ``@model_validator(mode="after")`` for cross-field constraints that need the full model.

    To attach a validator from this file to a Pydantic model, assign the factory result in the
    class body, e.g. ``_plane_validator = assert_plane()``. Avoid reusing the same attribute
    name for multiple validators, or earlier validators may be overwritten.

    For the ``Medium`` and ``Simulation`` class families, prefer explicit orchestration of
    cross-field checks in ``_run_after_validators()`` (with a short docstring).

    For more details: `Pydantic validators <https://docs.pydantic.dev/latest/concepts/validators/>`_
"""

FloatArray = Sequence[float] | NDArray


@cache
def _empty_field_monitor_schema() -> FieldMonitorSchema:
    """An empty core field-monitor schema, built once for the thin checks below to copy."""
    from flexcompute.em.monitor.schema import FieldMonitor as FieldMonitorSchema

    return FieldMonitorSchema.model_construct()


def _field_monitor_schema(**fields: Any) -> FieldMonitorSchema:
    """A core field-monitor schema holding ``fields``, for a thin check to pass to its rule.

    Copying an empty instance is about ten times faster than ``model_construct``, which builds
    the default sub-models on every call. The copy gets its own cache.
    """
    schema = _empty_field_monitor_schema().model_copy(update=fields)
    schema._cached_properties = {}
    return schema


def wrapped_angle_distance(angle: float, target: float, period: float) -> float:
    """Return the shortest distance between two angles on a periodic domain."""
    return abs((angle - target + period / 2) % period - period / 2)


def is_close_to_glancing_angle(angle_theta: float, cutoff: float) -> bool:
    """Check whether ``angle_theta`` is close to any odd multiple of ``π/2``."""
    return wrapped_angle_distance(angle_theta, np.pi / 2, np.pi) < cutoff


def points_outside_bounds(
    points: NDArray, bounds: NDArray, strict_inequality: Sequence[bool]
) -> NDArray:
    """Return a mask for points outside axis-aligned bounds."""
    points = np.asarray(points, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    outside_lower = np.zeros(points.shape[0], dtype=bool)
    outside_upper = np.zeros(points.shape[0], dtype=bool)
    for axis, strict in enumerate(strict_inequality):
        if strict:
            outside_lower |= points[:, axis] <= bounds[0, axis]
            outside_upper |= points[:, axis] >= bounds[1, axis]
        else:
            outside_lower |= points[:, axis] < bounds[0, axis]
            outside_upper |= points[:, axis] > bounds[1, axis]

    return outside_lower | outside_upper


def assert_line() -> Callable[[type, tuple[float, ...]], tuple[float, ...]]:
    """makes sure a field's ``size`` attribute has exactly 2 zeros"""

    @field_validator("size")
    @classmethod
    def is_line(cls: type, val: tuple[float, ...]) -> tuple[float, ...]:
        """Raise validation error if not 1 dimensional."""
        if val.count(0.0) != 2:
            raise ValidationError(f"'{cls.__name__}' object must be a line, given size={val}")
        return val

    return is_line


def assert_plane() -> Callable[[type, tuple[float, ...]], tuple[float, ...]]:
    """makes sure a field's ``size`` attribute has exactly 1 zero"""

    @field_validator("size")
    @classmethod
    def is_plane(cls: type, val: tuple[float, ...]) -> tuple[float, ...]:
        """Raise validation error if not planar."""
        # Thin check kept on the classes that stay off the construction path. The mode monitors,
        # which the microwave mode monitors extend, the beam profiles and the FlexRF ports keep it
        # for ``no moved schema``. The mode-structure monitor, the mode-plane analyzer and the
        # axis-aligned current spec keep it for ``performance``: it is their only rule, and
        # translating them on every construction would make them slower to build. The rule
        # reads only ``type`` and ``size``, which a field-monitor schema carries, so the ``type``
        # tag names the checked class.
        monitor = _field_monitor_schema(type=cls.__name__, size=val)
        raise_first_error(validate_size_planar(monitor), ValidationError)
        return val

    return is_plane


def assert_line_or_plane() -> Callable[[type, tuple[float, ...]], tuple[float, ...]]:
    """makes sure a field's ``size`` attribute has either 1 or 2 zeros"""

    @field_validator("size")
    @classmethod
    def is_line_or_plane(cls: type, val: tuple[float, ...]) -> tuple[float, ...]:
        """Raise validation error if not a line or plane."""
        if val.count(0.0) == 0 or val.count(0.0) == 3:
            raise ValidationError(
                f"'{cls.__name__}' object must be a line or a plane, given size={val}. "
            )
        return val

    return is_line_or_plane


def assert_volumetric() -> Callable[[type, tuple[float, ...]], tuple[float, ...]]:
    """makes sure a field's ``size`` attribute has no zero entry"""

    @field_validator("size")
    @classmethod
    def is_volumetric(cls: type, val: tuple[float, ...]) -> tuple[float, ...]:
        """Raise validation error if volume is 0."""
        if val.count(0.0) > 0:
            raise ValidationError(
                f"'{cls.__name__}' object must be volumetric, given size={val}. "
                "If intending to make a 2D simulation, please set the size of "
                f"'{cls.__name__}' along the zero dimension to a dummy non-zero value."
            )
        return val

    return is_volumetric


# FIXME: this validator doesn't do anything
def validate_name_str() -> Callable[[type, str | None], str | None]:
    """make sure the name does not include [, ] (used for default names)"""

    @field_validator("name")
    @classmethod
    def field_has_unique_names(cls: type, val: str | None) -> str | None:
        """raise exception if '[' or ']' in name"""
        # if val and ('[' in val or ']' in val):
        #     raise SetupError(f"'[' or ']' not allowed in name: {val} (used for defaults)")
        return val

    return field_has_unique_names


def assert_unique_names(
    *field_names: str,
) -> Callable[[type, Sequence[Any], FieldValidationInfo], Sequence[Any]]:
    """makes sure all elements of a field have unique .name values"""

    @field_validator(*field_names)
    @classmethod
    def field_has_unique_names(
        cls: type, val: Sequence[Any], info: FieldValidationInfo
    ) -> Sequence[Any]:
        """make sure each element of val has a unique name (if specified)."""
        field_names = [field.name for field in val if field.name]
        unique_names = set(field_names)
        if len(unique_names) != len(field_names):
            raise SetupError(f"'{info.field_name}' names are not unique, given {field_names}.")
        return val

    return field_has_unique_names


def enforce_monitor_fields_present() -> Callable[[AbstractFieldData], AbstractFieldData]:
    """Make sure all of the fields in the monitor are present in the corresponding data."""

    @model_validator(mode="after")
    def _contains_fields(self: AbstractFieldData) -> AbstractFieldData:
        """Make sure the initially specified fields are here."""
        # Thin check kept for ``no moved schema``: field data has no moved schema and runs no
        # construction path.
        _present(self, validate_monitor_fields_present(self.monitor.fields, self.field_components))
        return self

    return _contains_fields


def warn_if_dataset_none(
    field_name: str,
) -> Callable[[type, dict[str, Any] | None], dict[str, Any] | None]:
    """Warn if a Dataset field has None in its dictionary."""

    @field_validator(field_name, mode="before")
    @classmethod
    def _warn_if_none(cls: type, val: dict[str, Any] | None) -> dict[str, Any] | None:
        """Warn if the DataArrays fail to load."""
        if isinstance(val, dict):
            if any((v in DATA_ARRAY_MAP for _, v in val.items() if isinstance(v, str))):
                log.warning(f"Loading {field_name} without data.", custom_loc=[field_name])
                return None
        return val

    return _warn_if_none


def warn_backward_waist_distance(field_name: str) -> Callable[[T], T]:
    """Warn about changed waist distance behavior for backward-propagating beams."""

    @model_validator(mode="after")
    def _warn_backward_nonzero(self: T) -> T:
        """Emit warning about changed waist distance interpretation."""
        direction = self.direction
        if direction != "-":
            return self
        waist_value = getattr(self, field_name)
        waist_array = np.atleast_1d(waist_value)
        if not np.all(np.isclose(waist_array, 0.0)):
            log.warning(
                f"Starting in version 2.11, the behavior of {self.__class__.__name__} with direction '-' "
                f"and non-zero '{field_name}' has changed. The waist position is now defined "
                "consistently for both forward- and backward-propagating beams: a positive "
                f"'{field_name}' always places the beam waist behind the source/monitor plane "
                "(toward the negative normal axis). This ensures reciprocity between Gaussian "
                "sources and overlap monitors used for port-based S-matrix calculations. "
                "If your simulation relied on the previous behavior (where the waist position "
                "flipped with direction), you may need to adjust your waist distance values.",
                log_once=True,
            )
        return self

    return _warn_backward_nonzero


def _assert_min_freq(freqs: FloatArray, msg_start: str) -> None:
    """Check if all ``freqs`` are above the minimum frequency."""
    if np.min(freqs) < MIN_FREQUENCY:
        raise ValidationError(
            f"{msg_start} must be no lower than {MIN_FREQUENCY:.0e} Hz. "
            "Note that the unit of frequency is 'Hz'."
        )


def validate_colocated_integration() -> Callable[[type, bool, FieldValidationInfo], bool]:
    """Ensure use_colocated_integration=False is only used with colocate=False."""

    @field_validator("use_colocated_integration")
    @classmethod
    def _check_colocated_integration(cls: type, val: bool, info: FieldValidationInfo) -> bool:
        """Allow ``use_colocated_integration=False`` only with ``colocate=False``."""
        # Thin check kept for ``no moved schema`` on the monitors that stay off the construction
        # path: the EME field monitor and the microwave mode monitors have no moved schema, so the
        # mode monitors they extend stay off too. The rule reads only the two fields, which a
        # field-monitor schema carries.
        monitor = _field_monitor_schema(
            colocate=info.data.get("colocate", True), use_colocated_integration=val
        )
        raise_first_error(colocated_integration_rule(monitor), ValidationError)
        return val

    return _check_colocated_integration


# The two ``freqs`` factories are thin checks kept on the classes that stay off the construction
# path. The mode monitors, which the microwave mode monitors extend, and the component modelers
# keep them for ``no moved schema``. The point-field monitor and the medium-property monitors keep
# them for ``performance``: translating a point cloud is too slow, and the medium-property
# monitors would build slower for checks that are their only rules. The rules read only ``type``
# and ``freqs``, which a field-monitor schema carries, so the ``type`` tag names the checked class.


def validate_freqs_min() -> Callable[[type, FreqArray], FreqArray]:
    """Validate lower bound for monitor, and mode solver frequencies."""

    @field_validator("freqs")
    @classmethod
    def freqs_lower_bound(cls: type, val: FreqArray) -> FreqArray:
        """Raise validation error if any of ``freqs`` is lower than ``MIN_FREQUENCY``."""
        monitor = _field_monitor_schema(type=cls.__name__, freqs=val)
        raise_first_error(freqs_min_rule(monitor), ValidationError)
        return val

    return freqs_lower_bound


def validate_freqs_not_empty() -> Callable[[type, FreqArray], FreqArray]:
    """Validate that the array of frequencies is not empty."""

    @field_validator("freqs")
    @classmethod
    def freqs_not_empty(cls: type, val: FreqArray) -> FreqArray:
        """Raise validation error if ``freqs`` is an empty Tuple."""
        monitor = _field_monitor_schema(type=cls.__name__, freqs=val)
        raise_first_error(freqs_not_empty_rule(monitor), ValidationError)
        return val

    return freqs_not_empty


def validate_freqs_unique() -> Callable[[AbstractComponentModeler, FreqArray], FreqArray]:
    """Validate that the array of frequencies does not have duplicate entries."""

    @field_validator("freqs")
    @classmethod
    def freqs_unique(cls: AbstractComponentModeler, val: FreqArray) -> FreqArray:
        """Raise validation error if ``freqs`` has duplicate entries."""
        if len(set(val)) != len(val):
            raise ValidationError(f"'{cls.__name__}.freqs' must not contain duplicate entries.")
        return val

    return freqs_unique


def validate_freqs_num_not_too_many(
    warn_num_freqs: int,
) -> Callable[[type, FreqArray, FieldValidationInfo], FreqArray]:
    """Warn if the number of ``freqs`` exceeds ``warn_num_freqs``.

    When the instance has a non-empty ``name`` available on ``info.data``, it
    is used in the warning message; otherwise the class name is used.
    """

    @field_validator("freqs")
    @classmethod
    def _warn_num_freqs(cls: type, val: FreqArray, info: FieldValidationInfo) -> FreqArray:
        """Warn if number of frequencies is too large."""
        if len(val) > warn_num_freqs:
            # Prefer the instance's ``name`` so the warning identifies the specific
            # offending instance; fall back to the class name when ``name`` is
            # absent or empty.
            name = info.data.get("name")
            identifier = f"'{name}'" if name else f"'{cls.__name__}'"
            log.warning(
                f"A large number ({len(val)}) of frequencies detected in {identifier}. "
                "This can lead to solver slow-down and increased cost. "
                "Consider decreasing the number of frequencies. This may become a "
                "hard limit in future Tidy3D versions.",
                custom_loc=["freqs"],
            )
        return val

    return _warn_num_freqs


def _warn_unsupported_traced_argument(
    *names: str,
) -> Callable[[type, Any, FieldValidationInfo], Any]:
    @field_validator(*names)
    @classmethod
    @always_validate
    def _warn_traced_arg(cls: type, val: Any, info: FieldValidationInfo) -> Any:
        if hasbox(val):
            log.warning(
                f"Field '{info.field_name}' of '{cls.__name__}' received an autograd tracer "
                f"(i.e., a value being tracked for automatic differentiation). "
                f"Automatic differentiation through this field is unsupported, "
                f"so the tracer has been converted to its static value. "
                f"If you want to avoid this warning, you manually unbox the value "
                f"using the 'autograd.tracer.getval' function before passing it to Tidy3D."
            )
            return get_static(val)
        return val

    return _warn_traced_arg
