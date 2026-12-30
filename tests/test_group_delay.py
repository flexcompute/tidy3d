"""Tests for group-delay (time-of-flight) helpers."""

from __future__ import annotations

import numpy as np
import pytest
from tidy3d.plugins.smatrix.group_delay import (
    check_group_delay,
    group_delay_from_phase,
    group_delay_from_sparameter,
    group_delay_from_sparameters,
    group_delay_metadata,
    phase_compensation_rad,
)

C_M_S = 299_792_458.0


def _linear_phase(tau_fs: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    wavelength_um = np.linspace(1.5, 1.6, 101)
    omega = 2 * np.pi * C_M_S / (wavelength_um * 1e-6)
    return wavelength_um, -omega * tau_fs * 1e-15


def test_group_delay_from_phase_recovers_constant_delay() -> None:
    wavelength_um, phase_rad = _linear_phase()
    tau = group_delay_from_phase(wavelength_um, phase_rad)
    np.testing.assert_allclose(tau, 100.0, atol=1e-6)


def test_group_delay_from_phase_descending_wavelength() -> None:
    wavelength_um, phase_rad = _linear_phase()
    tau = group_delay_from_phase(wavelength_um[::-1], phase_rad[::-1])
    np.testing.assert_allclose(tau, 100.0, atol=1e-6)


def test_group_delay_from_sparameter_recovers_constant_delay() -> None:
    wavelength_um, phase_rad = _linear_phase()
    tau = group_delay_from_sparameter(wavelength_um, np.exp(1j * phase_rad))
    np.testing.assert_allclose(tau, 100.0, atol=1e-6)


def test_group_delay_metadata_kappa_t() -> None:
    metadata = group_delay_metadata(100.0, 600.0, wavelength_um=1.55)
    vacuum_fs = 100.0 * 1e-6 / C_M_S * 1e15
    assert metadata["vacuum_transit_fs"] == pytest.approx(vacuum_fs)
    assert metadata["residual_delay_fs"] == pytest.approx(600.0 - vacuum_fs)
    assert metadata["kappa_t"] == pytest.approx(600.0 / vacuum_fs - 1)
    assert metadata["wavelength_um"] == 1.55
    # kappa_t predicts the delay of a scaled copy: tau = (1 + kappa_t) L / c.
    scaled = group_delay_metadata(200.0, 1200.0)
    assert scaled["kappa_t"] == pytest.approx(metadata["kappa_t"])


def test_check_group_delay_flat_trace_passes_at_zero_tolerance() -> None:
    result = check_group_delay(np.full(3, 87.9), 0.0)
    assert result.passed
    assert result.rms_deviation_fs == 0.0
    assert result.mean_fs == pytest.approx(87.9)
    assert result.spread_fs == 0.0


def test_check_group_delay_varying_trace_fails() -> None:
    result = check_group_delay(np.array([0.0, 10.0, 20.0]), 1.0)
    assert not result.passed
    assert result.mean_fs == pytest.approx(10.0)
    assert result.spread_fs == pytest.approx(18.0)


def test_phase_compensation_cancels_residual_phase() -> None:
    # A residual delay kappa_t * L / c leaves -2*pi*df*kappa_t*L/c of
    # phase at the offset; the compensation must cancel, not double, it.
    residual_rad = -2 * np.pi * 10e9 * 0.796 * 100e-6 / C_M_S
    assert residual_rad == pytest.approx(-0.01668, abs=1e-5)
    compensation = phase_compensation_rad(10e9, 0.796, 100.0)
    assert residual_rad + compensation == pytest.approx(0.0, abs=1e-12)


def test_group_delay_from_phase_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="finite"):
        group_delay_from_phase([1.54, 1.55, np.inf], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        group_delay_from_phase([1.54, 1.55], [0.0, np.nan])
    with pytest.raises(ValueError, match="monotonic"):
        group_delay_from_phase([1.55, 1.55], [0.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        group_delay_from_phase([-1.55, 1.55], [0.0, 1.0])
    with pytest.raises(ValueError, match="same shape"):
        group_delay_from_phase([1.54, 1.55, 1.56], [0.0, 1.0])
    with pytest.raises(ValueError, match="1-D"):
        group_delay_from_phase([[1.54, 1.55]], [[0.0, 1.0]])


def test_group_delay_from_sparameter_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="zeros"):
        group_delay_from_sparameter([1.54, 1.55], [1.0 + 0j, 0j])
    with pytest.raises(ValueError, match="finite"):
        group_delay_from_sparameter([1.54, 1.55], [1.0 + 0j, np.inf + 0j])
    with pytest.raises(ValueError, match="same shape"):
        group_delay_from_sparameter([1.54, 1.55, 1.56], [1.0 + 0j, 1.0 + 0j])


def test_metadata_check_and_compensation_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="length_um"):
        group_delay_metadata(0.0, 100.0)
    with pytest.raises(ValueError, match="finite"):
        group_delay_metadata(100.0, np.inf)
    with pytest.raises(ValueError, match="wavelength_um"):
        group_delay_metadata(100.0, 100.0, wavelength_um=-1.55)
    with pytest.raises(ValueError, match="tolerance_fs"):
        check_group_delay([1.0, 2.0], -1.0)
    with pytest.raises(ValueError, match="finite"):
        check_group_delay([1.0, np.inf], 1.0)
    with pytest.raises(ValueError, match="length_um"):
        phase_compensation_rad(10e9, 0.796, 0.0)
    with pytest.raises(ValueError, match="finite"):
        phase_compensation_rad(np.inf, 0.796, 100.0)
    with pytest.raises(ValueError, match="finite"):
        phase_compensation_rad(10e9, np.nan, 100.0)


def test_group_delay_from_sparameters_dict() -> None:
    wavelength_um, phase_rad = _linear_phase()
    sp = {
        "wavelengths": wavelength_um,
        "o1@0,o2@0": np.exp(1j * phase_rad),
        "o1@0,o3@0": np.exp(1j * phase_rad * 2),
    }
    delays = group_delay_from_sparameters(sp)
    np.testing.assert_allclose(delays["wavelengths"], wavelength_um)
    np.testing.assert_allclose(delays["o1@0,o2@0"], 100.0, atol=1e-6)
    np.testing.assert_allclose(delays["o1@0,o3@0"], 200.0, atol=1e-6)
    selected = group_delay_from_sparameters(sp, keys=["o1@0,o3@0"])
    assert list(selected) == ["wavelengths", "o1@0,o3@0"]


def test_group_delay_from_sparameters_rejects_bad_input() -> None:
    wavelength_um, phase_rad = _linear_phase()
    sp = {"wavelengths": wavelength_um, "o1@0,o2@0": np.exp(1j * phase_rad)}
    with pytest.raises(ValueError, match="Did not find"):
        group_delay_from_sparameters(sp, keys=["o1@0,o9@0"])
    with pytest.raises(ValueError, match="Did not find"):
        group_delay_from_sparameters({"o1@0,o2@0": np.exp(1j * phase_rad)})
