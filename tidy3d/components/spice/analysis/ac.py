from __future__ import annotations

from abc import ABC
from typing import ClassVar

from pydantic import Field

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.spice.analysis.dc import (
    IsothermalSteadyChargeDCAnalysis,
    SteadyChargeDCAnalysis,
)
from tidy3d.components.types import ArrayFloat1D
from tidy3d.constants import HERTZ, VOLT


class AbstractSSACAnalysis(Tidy3dBaseModel, ABC):
    """
    Abstract base class for Small-Signal AC (SSAC) analysis parameters.

    Notes
    -----
    The device equations are linearized around a DC operating point and solved for the
    small-signal response at each frequency in ``freqs``.

    Examples
    --------
    >>> import tidy3d as td
    >>> freq_range = td.FreqRange.from_freq_interval(1e3, 1e6)
    >>> sweep_freqs = freq_range.sweep_decade(num_points_per_decade=10)
    >>> ssac_spec = td.SSACAnalysis(freqs=sweep_freqs)
    """

    freqs: ArrayFloat1D = Field(
        title="Small Signal AC Frequencies",
        description="Frequencies of the small-signal analysis. The simulation must contain "
        "one :class:`.SSACVoltageSource`.",
        json_schema_extra={"units": HERTZ},
    )

    at_voltages: ArrayFloat1D | None = Field(
        default=None,
        title="SSAC Bias Voltages",
        description="DC bias voltages at which the small-signal analysis runs. Each must be "
        "a voltage of the DC sweep, or the bias of the :class:`.SSACVoltageSource` when "
        "nothing is swept. A non-empty array requires the accelerated solver. If ``None`` or "
        "empty, the accelerated solver runs the analysis only at the last entry of the swept "
        "voltage array, and the legacy solver at 0 V and at every voltage of the sweep.",
        json_schema_extra={"units": VOLT},
    )


class SSACAnalysis(SteadyChargeDCAnalysis, AbstractSSACAnalysis):
    """
    Small-signal AC (SSAC) analysis of a charge simulation.

    Notes
    -----
    The DC operating point is solved as in :class:`.SteadyChargeDCAnalysis`. With a
    :class:`.DistributedGeneration`, the accelerated solver also returns
    ``DeviceCharacteristics.ac_photocurrent_voltage``.

    Examples
    --------
    >>> import tidy3d as td
    >>> freq_range = td.FreqRange.from_freq_interval(1e3, 1e6)
    >>> sweep_freqs = freq_range.sweep_decade(num_points_per_decade=10)
    >>> ssac_spec = td.SSACAnalysis(freqs=sweep_freqs)
    """

    # The DC default would send a scalar 'temperature' to a class with no AC fields.
    _isothermal_equivalent: ClassVar[str] = "IsothermalSSACAnalysis"


class IsothermalSSACAnalysis(IsothermalSteadyChargeDCAnalysis, AbstractSSACAnalysis):
    """
    Small-signal AC (SSAC) analysis of a charge simulation at a uniform lattice temperature.

    Notes
    -----
    With a :class:`.DistributedGeneration`, the accelerated solver also returns
    ``DeviceCharacteristics.ac_photocurrent_voltage``.

    Examples
    --------
    >>> import tidy3d as td
    >>> freq_range = td.FreqRange.from_freq_interval(1e3, 1e6)
    >>> sweep_freqs = freq_range.sweep_decade(num_points_per_decade=10)
    >>> ssac_spec = td.IsothermalSSACAnalysis(freqs=sweep_freqs)
    """
