"""Group-delay (time-of-flight) helpers for S-parameter spectra.

Layout and S-parameters alone do not say how long light takes to traverse
a structure, nor how that delay varies with wavelength. Two paths with the
same drawn length can arrive at different times, and a device whose phase
slope walks with wavelength distorts pulses even when its magnitude
response is flat.

This module derives that timing from a simulated or measured phase
spectrum, ``tau = -d(phi) / d(omega)``, and records it as serialisable
metadata. The dimensionless residual coefficient
``kappa_t = tau / (L / c) - 1`` expresses the delay relative to vacuum
transit over the same length. Reusing ``kappa_t`` for a scaled copy of a
structure assumes the delay per unit length (equivalently the group
index) stays constant over the band of interest; in a dispersive
material, scaling the geometry and the wavelength together can change
the group index, so a reused ``kappa_t`` can give the wrong delay.

All functions are solver-independent (numpy only) and work on spectra
that a simulation or measurement already produced. Nothing here
validates a design for fabrication.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "GroupDelayCheck",
    "check_group_delay",
    "group_delay_from_phase",
    "group_delay_from_sparameter",
    "group_delay_from_sparameters",
    "group_delay_metadata",
    "phase_compensation_rad",
]

_C_M_S = 299_792_458.0
"""Speed of light in vacuum (m/s)."""


@dataclass(frozen=True)
class GroupDelayCheck:
    """Result of :func:`check_group_delay`.

    Attributes:
        passed: Whether the RMS delay deviation is within tolerance.
        mean_fs: Mean group delay over the band (fs).
        rms_deviation_fs: RMS deviation from the mean delay (fs).
        spread_fs: p95 minus p5 group delay over the band (fs).
        tolerance_fs: Tolerance the RMS deviation was checked against (fs).
    """

    passed: bool
    mean_fs: float
    rms_deviation_fs: float
    spread_fs: float
    tolerance_fs: float


def _as_finite_1d(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return ``values`` as a finite 1-D float64 array or raise."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        msg = f"{name} must be 1-D with at least two points"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return array


def _check_wavelength(wavelength_um: NDArray[np.float64]) -> None:
    """Validate positive, strictly monotonic wavelengths."""
    if np.any(wavelength_um <= 0):
        msg = "wavelength_um must contain only positive values"
        raise ValueError(msg)
    steps = np.diff(wavelength_um)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        msg = "wavelength_um must be strictly monotonic"
        raise ValueError(msg)


def group_delay_from_phase(
    wavelength_um: ArrayLike,
    phase_rad: ArrayLike,
) -> NDArray[np.float64]:
    """Compute group delay from an unwrapped phase spectrum.

    Args:
        wavelength_um: Wavelengths in um, strictly monotonic.
        phase_rad: Unwrapped phase in radians at each wavelength
            (transmission or reflection; the sign convention is the
            caller's, ``tau`` follows ``-d(phi) / d(omega)``).

    Returns:
        Group delay in fs at each wavelength, in the input order.

    Raises:
        ValueError: If the inputs are not finite 1-D arrays of the same
            shape with at least two points, or the wavelengths are not
            positive and strictly monotonic.
    """
    wavelength = _as_finite_1d(wavelength_um, "wavelength_um")
    phase = _as_finite_1d(phase_rad, "phase_rad")
    if wavelength.shape != phase.shape:
        msg = "wavelength_um and phase_rad must have the same shape"
        raise ValueError(msg)
    _check_wavelength(wavelength)
    omega = 2 * np.pi * _C_M_S / (wavelength * 1e-6)
    order = np.argsort(omega)
    tau_sorted = -np.gradient(phase[order], omega[order]) * 1e15
    tau = np.empty_like(tau_sorted)
    tau[order] = tau_sorted
    return tau


def group_delay_from_sparameter(
    wavelength_um: ArrayLike,
    sparameter: ArrayLike,
) -> NDArray[np.float64]:
    """Compute group delay from a complex S-parameter spectrum.

    The phase is unwrapped along the input order before differentiating,
    so the wavelength sweep must be sampled finely enough that the true
    phase step between neighbouring points stays below pi radians.

    Args:
        wavelength_um: Wavelengths in um, strictly monotonic.
        sparameter: Complex S-parameter at each wavelength.

    Returns:
        Group delay in fs at each wavelength, in the input order.

    Raises:
        ValueError: If the inputs are not finite 1-D arrays of the same
            shape with at least two points, the wavelengths are not
            positive and strictly monotonic, or an S-parameter is zero
            (its phase is undefined).
    """
    wavelength = _as_finite_1d(wavelength_um, "wavelength_um")
    values = np.asarray(sparameter, dtype=np.complex128)
    if values.ndim != 1 or values.size < 2:
        msg = "sparameter must be 1-D with at least two points"
        raise ValueError(msg)
    if wavelength.shape != values.shape:
        msg = "wavelength_um and sparameter must have the same shape"
        raise ValueError(msg)
    if not np.all(np.isfinite(values)):
        msg = "sparameter must contain only finite values"
        raise ValueError(msg)
    if np.any(values == 0):
        msg = "sparameter must not contain zeros (phase is undefined)"
        raise ValueError(msg)
    phase = np.unwrap(np.angle(values))
    return group_delay_from_phase(wavelength, phase)


def group_delay_from_sparameters(
    sp: Mapping[str, Any],
    keys: Sequence[str] | None = None,
    wavelength_key: str = "wavelengths",
) -> dict[str, NDArray[np.float64]]:
    """Compute group delay for every port pair in an S-parameter dict.

    This is the dict-level counterpart of
    :func:`group_delay_from_sparameter`, for S-parameter dictionaries
    as exported by simulation tooling: ``sp[wavelength_key]`` holds
    wavelengths in um and every other key (for example
    ``"o1@0,o2@0"``) holds a complex S-parameter array.

    Args:
        sp: S-parameter dictionary with wavelengths in um under
            ``wavelength_key`` and complex S-parameter arrays under
            port-pair keys.
        keys: Port-pair keys to process. Defaults to every key other
            than ``wavelength_key``.
        wavelength_key: Key holding the wavelength array, in um.

    Returns:
        Dictionary with the wavelength array under ``wavelength_key``
        and the group delay in fs under each processed port-pair key,
        in the input wavelength order.

    Raises:
        ValueError: If ``wavelength_key`` or a requested key is
            missing, or any spectrum fails validation in
            :func:`group_delay_from_sparameter`.
    """
    if wavelength_key not in sp:
        msg = f"Did not find {wavelength_key!r} in {list(sp.keys())}"
        raise ValueError(msg)
    wavelength = _as_finite_1d(sp[wavelength_key], "wavelength_um")
    _check_wavelength(wavelength)
    selected = (
        tuple(key for key in sp if key != wavelength_key)
        if keys is None
        else tuple(keys)
    )
    delays: dict[str, NDArray[np.float64]] = {wavelength_key: wavelength}
    for key in selected:
        if key not in sp:
            msg = f"Did not find {key!r} in {list(sp.keys())}"
            raise ValueError(msg)
        delays[key] = group_delay_from_sparameter(wavelength, sp[key])
    return delays


def group_delay_metadata(
    length_um: float,
    group_delay_fs: float,
    wavelength_um: float | None = None,
) -> dict[str, float]:
    """Serialisable time metadata for a structure of ``length_um``.

    Records the group delay, the vacuum transit time ``L / c``, the
    residual delay over vacuum, and ``kappa_t = tau / (L / c) - 1``,
    the dimensionless coefficient that predicts the band-averaged delay
    of a scaled copy of the same structure over the same relative band,
    ``tau = (1 + kappa_t) * L / c``. That prediction assumes the delay
    per unit length (equivalently the group index) stays constant; in a
    dispersive material, scaling the geometry and the wavelength
    together can change the group index, so a reused ``kappa_t`` can
    give the wrong delay.

    Args:
        length_um: Structure length in um. Must be positive.
        group_delay_fs: Group delay in fs. May be negative (anomalous
            delay, for example in reflection).
        wavelength_um: Optional wavelength in um the delay refers to.

    Returns:
        Dictionary of floats, ready to serialise (for example to JSON).

    Raises:
        ValueError: If any input is non-finite, ``length_um`` is not
            positive, or ``wavelength_um`` is not positive.
    """
    if not np.isfinite(length_um) or length_um <= 0:
        msg = "length_um must be positive and finite"
        raise ValueError(msg)
    if not np.isfinite(group_delay_fs):
        msg = "group_delay_fs must be finite"
        raise ValueError(msg)
    vacuum_fs = length_um * 1e-6 / _C_M_S * 1e15
    metadata = {
        "length_um": float(length_um),
        "group_delay_fs": float(group_delay_fs),
        "vacuum_transit_fs": float(vacuum_fs),
        "residual_delay_fs": float(group_delay_fs - vacuum_fs),
        "kappa_t": float(group_delay_fs / vacuum_fs - 1),
    }
    if wavelength_um is not None:
        if not np.isfinite(wavelength_um) or wavelength_um <= 0:
            msg = "wavelength_um must be positive and finite"
            raise ValueError(msg)
        metadata["wavelength_um"] = float(wavelength_um)
    return metadata


def check_group_delay(
    group_delay_fs: ArrayLike,
    tolerance_fs: float,
) -> GroupDelayCheck:
    """Check that group-delay variation over a band stays in tolerance.

    A flat delay only shifts a pulse in time; variation across the band
    distorts it. The check therefore bounds the RMS deviation from the
    mean delay (and reports the p95-p5 spread), not the mean itself.

    Args:
        group_delay_fs: Group delay samples over the band, in fs.
        tolerance_fs: Maximum allowed RMS deviation, in fs.

    Returns:
        A :class:`GroupDelayCheck` with the verdict and statistics.

    Raises:
        ValueError: If the samples are not a finite 1-D array with at
            least two points, or the tolerance is negative or non-finite.
    """
    tau = _as_finite_1d(group_delay_fs, "group_delay_fs")
    if not np.isfinite(tolerance_fs) or tolerance_fs < 0:
        msg = "tolerance_fs must be non-negative and finite"
        raise ValueError(msg)
    # Center on the first sample so a perfectly flat trace has an RMS
    # deviation of exactly zero instead of a rounding-level residue.
    centered = tau - tau[0]
    mean = float(tau[0] + np.mean(centered))
    rms = float(np.sqrt(np.mean((centered - np.mean(centered)) ** 2)))
    spread = float(np.percentile(tau, 95) - np.percentile(tau, 5))
    return GroupDelayCheck(
        passed=bool(rms <= tolerance_fs),
        mean_fs=mean,
        rms_deviation_fs=rms,
        spread_fs=spread,
        tolerance_fs=float(tolerance_fs),
    )


def phase_compensation_rad(
    frequency_offset_hz: float,
    kappa_t: float,
    length_um: float,
) -> float:
    """Phase to pre-apply to cancel systematic group delay at an offset.

    With ``tau = -d(phi) / d(omega)``, a residual delay
    ``kappa_t * L / c`` leaves a residual phase of
    ``-2 * pi * df * kappa_t * L / c`` at a frequency offset ``df`` from
    the design frequency. Programming the opposite phase,
    ``+2 * pi * df * kappa_t * L / c`` (for example on interferometer
    phase shifters), cancels that error; it does not remove random
    per-device phase error. Reusing ``kappa_t`` assumes the delay per
    unit length stays constant over the band.

    Args:
        frequency_offset_hz: Offset from the design frequency, in Hz.
        kappa_t: Dimensionless residual delay coefficient, as recorded
            by :func:`group_delay_metadata`.
        length_um: Structure length in um. Must be positive.

    Returns:
        Compensation phase in radians to add at the offset frequency.

    Raises:
        ValueError: If any input is non-finite or ``length_um`` is not
            positive.
    """
    if not np.isfinite(frequency_offset_hz):
        msg = "frequency_offset_hz must be finite"
        raise ValueError(msg)
    if not np.isfinite(kappa_t):
        msg = "kappa_t must be finite"
        raise ValueError(msg)
    if not np.isfinite(length_um) or length_um <= 0:
        msg = "length_um must be positive and finite"
        raise ValueError(msg)
    residual_s = kappa_t * (length_um * 1e-6) / _C_M_S
    return float(2 * np.pi * frequency_offset_hz * residual_s)
