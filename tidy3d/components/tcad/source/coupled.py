"""Defines heat-charge material specifications for 'HeatChargeSimulation'"""

from __future__ import annotations

from tidy3d.components.tcad.source.abstract import GlobalHeatChargeSource


class HeatFromElectricSource(GlobalHeatChargeSource):
    """Volumetric heat source generated from an electric simulation.

    Notes
    -----

        The source applies the Joule heating of a conduction simulation to the heat
        simulation that runs after it in the same :class:`.HeatChargeSimulation`. The
        simulation must therefore define both a conduction problem, with :class:`.VoltageBC`
        boundaries and no :class:`.SemiconductorMedium`, and a heat problem, with heat
        boundary conditions such as :class:`.TemperatureBC`.

        It is rejected in a charge simulation that does not solve the lattice temperature,
        because a charge simulation solves a list of bias points and a heat simulation
        solves once. Record the heating with a :class:`.SelfHeatingMonitor` instead and pass
        the chosen bias point to a separate heat simulation as a :class:`.HeatSource` (see
        :ref:`charge-self-heating`). In a charge simulation that solves the lattice
        temperature, such as :class:`.SteadyChargeDCAnalysis` without ``temperature``, the
        heating is already coupled and the source is ignored with a warning.

    Example
    -------
    >>> heat_source = HeatFromElectricSource()
    """
