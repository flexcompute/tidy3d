"""
Our DC sources ultimately need to follow this standard form if we want to enable full electrical integration.

```
11.3.2 .DC: DC Transfer Function

General form:

    .dc srcnam vstart vstop vincr [src2 start2 stop2 incr2]

Examples:

    .dc VIN 0.25 5.0 0.25
    .dc VDS 0 10 .5 VGS 0 5 1
    .dc VCE 0 10 .25 IB 0 10u 1u
    .dc RLoad 1k 2k 100
    .dc TEMP -15 75 5
```

"""

from __future__ import annotations

from typing import Literal

from flexcompute.core.validation import raise_first_error
from pydantic import Field, FiniteFloat, field_validator

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.types import ArrayFloat1D
from tidy3d.constants import AMP, VOLT
from tidy3d.log import log


class DCVoltageSource(Tidy3dBaseModel):
    """
    DC voltage source for a :class:`.VoltageBC`.

    Notes
    -----
    In a charge simulation an array of voltages sweeps the contact, and results are
    reported at each voltage. The accelerated solver solves 0 V first, then the positive
    voltages in increasing order, each from the previous solution. It then starts again from
    the 0 V solution and solves the negative voltages by increasing magnitude. It solves and
    reports an exactly repeated voltage once, and a voltage within 1e-7 V of zero as 0 V.
    Repeated voltages draw a warning. Only one terminal may sweep. A conduction simulation
    takes a single voltage.

    Examples
    --------
    >>> import tidy3d as td
    >>> voltages = [-0.5, 0, 1, 2, 3, 4]
    >>> voltage_source = td.DCVoltageSource(voltage=voltages)
    """

    name: str | None = Field(
        default=None,
        title="Name",
        description="Unique name for the DC voltage source",
        min_length=1,
    )

    voltage: ArrayFloat1D = Field(
        title="Voltage",
        description="Contact voltage. In a charge simulation an array sweeps the contact.",
        json_schema_extra={"units": VOLT},
    )

    # TODO: This should have always been in the field above but was introduced wrongly as a
    # standalone field. Keeping for compatibility, remove in 3.0.
    units: Literal[VOLT] = VOLT

    # Stays a field adapter, so a voltage error reports together with other field errors.
    @field_validator("voltage")
    @classmethod
    def check_voltage(cls, val: ArrayFloat1D) -> ArrayFloat1D:
        from flexcompute.spice.schema.sources import (
            DCVoltageSource as DCVoltageSourceSchema,
        )
        from flexcompute.spice.validation import validate_dc_voltage

        source = DCVoltageSourceSchema.model_construct(voltage=val)
        raise_first_error(validate_dc_voltage(source), ValueError)
        return val

    @field_validator("voltage")
    @classmethod
    def check_repeated_voltage(cls, val: ArrayFloat1D) -> ArrayFloat1D:
        """Warn if repeated voltage values are present, treating 0 and -0 as the same value.

        Uses tolerance-based comparison to handle floating-point representation
        differences (e.g., values from single vs double precision sources).
        """
        from flexcompute.spice.schema.sources import (
            DCVoltageSource as DCVoltageSourceSchema,
        )
        from flexcompute.spice.validation import validate_repeated_dc_voltage

        source = DCVoltageSourceSchema.model_construct(voltage=val)
        for diagnostic in validate_repeated_dc_voltage(source):
            log.warning(diagnostic.message)
        return val


class GroundVoltage(Tidy3dBaseModel):
    """
    Ground voltage source, which holds its contact at 0 V.

    Notes
    -----
    The accelerated solver applies every source voltage as given, so ``GroundVoltage()`` is
    equivalent to ``DCVoltageSource(voltage=0)``. Without a :class:`GroundVoltage`, the legacy
    solver shifts all voltages so that the smallest single-valued source voltage becomes 0 V.
    Voltage arrays do not take part in this choice.

    Example
    -------
    >>> import tidy3d as td
    >>> ground_source = td.GroundVoltage()
    >>> voltage_bc = td.VoltageBC(source=ground_source)
    """


class DCCurrentSource(Tidy3dBaseModel):
    """
    DC current source for a :class:`.CurrentBC`.

    Notes
    -----
    The current is positive into the device and, in 2D, per micron of device depth. An
    array of currents sweeps the terminal, in the order described on
    :class:`.CurrentBC`, and an exactly repeated current is solved and reported once.
    Current sources are supported only in charge simulations on the accelerated solver.

    Example
    -------
    >>> import tidy3d as td
    >>> current_source = td.DCCurrentSource(current=0.4)
    >>> current_sweep = td.DCCurrentSource(current=[1e-6, 1e-5, 1e-4])
    """

    name: str | None = Field(
        default=None,
        title="Name",
        description="Unique name for the DC current source",
        min_length=1,
    )

    current: FiniteFloat | ArrayFloat1D = Field(
        title="Current",
        description="Terminal current, in A/um in 2D. An array sweeps the current.",
        json_schema_extra={"units": AMP},
    )

    # Stays a field adapter, as the voltage adapters above do, so a current error reports together
    # with other field errors: the construction path runs only after every field is valid.
    @field_validator("current")
    @classmethod
    def check_current(cls, val: float | ArrayFloat1D) -> float | ArrayFloat1D:
        """Reject non-finite and empty current arrays; a scalar is finite by type."""
        from flexcompute.spice.schema.sources import (
            DCCurrentSource as DCCurrentSourceSchema,
        )
        from flexcompute.spice.validation import validate_dc_current

        source = DCCurrentSourceSchema.model_construct(current=val)
        raise_first_error(validate_dc_current(source), ValueError)
        return val

    # TODO: This should have always been in the field above but was introduced wrongly as a
    # standalone field. Keeping for compatibility, remove in 3.0.
    units: Literal[AMP] = AMP
