from __future__ import annotations

from flexcompute.core.validation import raise_first_error
from pydantic import Field, PositiveFloat, field_validator

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.types import ArrayFloat1D
from tidy3d.constants import VOLT


class SSACVoltageSource(Tidy3dBaseModel):
    """
    Small-signal AC (SSAC) voltage source for a :class:`.VoltageBC`.

    Notes
    -----
    ``voltage`` sets the DC bias of the contact, and ``amplitude`` the amplitude of the
    small-signal voltage applied on top of it. A simulation may have only one terminal with an
    ``SSACVoltageSource``. An array of voltages also sweeps the contact in DC, as with a
    :class:`.DCVoltageSource`: the accelerated solver solves and reports an exactly repeated
    voltage once, and a voltage within 1e-7 V of zero as 0 V.

    The accelerated solver runs the small-signal analysis at the last entry of the swept
    voltage array, or at the voltages listed in the analysis ``at_voltages``. Without a sweep
    it runs at the bias of this source. The legacy solver runs it at 0 V and at every voltage
    of the sweep. The analysis
    is linear, so ``amplitude`` scales the small-signal current and leaves the admittance and
    capacitance unchanged.

    Examples
    --------
    >>> import tidy3d as td
    >>> ssac_source = td.SSACVoltageSource(
    ...     name="VIN",
    ...     voltage=0.8,  # DC bias voltage
    ...     amplitude=1e-3  # Small signal amplitude
    ... )
    """

    name: str | None = Field(
        default=None,
        title="Name",
        description="Unique name for the SSAC voltage source.",
        min_length=1,
    )

    voltage: ArrayFloat1D = Field(
        title="DC Bias Voltages",
        description="DC bias voltage of the contact. An array sweeps the contact.",
        json_schema_extra={"units": VOLT},
    )

    amplitude: PositiveFloat = Field(
        default=1.0,
        title="Small Signal Amplitude",
        description="Amplitude of the small-signal voltage.",
        json_schema_extra={"units": VOLT},
        allow_inf_nan=False,
    )

    # Stays a field adapter, so a voltage error reports together with other field errors.
    @field_validator("voltage")
    @classmethod
    def validate_voltage(cls, val: ArrayFloat1D) -> ArrayFloat1D:
        from flexcompute.spice.schema.sources import (
            SSACVoltageSource as SSACVoltageSourceSchema,
        )
        from flexcompute.spice.validation import validate_ac_voltage

        source = SSACVoltageSourceSchema.model_construct(voltage=val)
        raise_first_error(validate_ac_voltage(source), ValueError)
        return val
