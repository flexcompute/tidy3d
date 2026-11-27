"""Objects that define how data is recorded from simulation."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from tidy3d.components.tcad.monitors.abstract import HeatChargeMonitor


class SteadyPotentialMonitor(HeatChargeMonitor):
    """
    Electric potential (:math:`\\psi`) monitor for Charge and Conduction simulations.

    Notes
    -----
    Records the electric potential in V at each bias point. In a charge simulation on the
    accelerated solver, the potential is measured against the electron affinity of the
    reference semiconductor described in :class:`.VoltageBC`. The legacy solver ignores the electron affinity.

    Example
    -------
    >>> import tidy3d as td
    >>> voltage_monitor_z0 = td.SteadyPotentialMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="voltage_z0", unstructured=True,
    ... )
    """


class SteadyFreeCarrierMonitor(HeatChargeMonitor):
    """
    Free-carrier monitor for Charge simulations.

    Notes
    -----
    Records the electron and hole concentrations :math:`n` and :math:`p` in
    :math:`cm^{-3}` at each bias point.

    Example
    -------
    >>> import tidy3d as td
    >>> carrier_monitor_z0 = td.SteadyFreeCarrierMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="carrier_z0", unstructured=True,
    ... )
    """

    # NOTE: for the time being supporting unstructured
    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyEnergyBandMonitor(HeatChargeMonitor):
    """
    Energy band monitor for Charge simulations.

    Notes
    -----
    Records the conduction and valence band edges, the intrinsic Fermi level and the electron
    and hole quasi-Fermi levels in eV at each bias point. See :class:`.SteadyEnergyBandData`.

    Example
    -------
    >>> import tidy3d as td
    >>> energy_monitor_z0 = td.SteadyEnergyBandMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="bands_z0", unstructured=True,
    ... )
    """

    # NOTE: for the time being supporting unstructured
    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyCapacitanceMonitor(HeatChargeMonitor):
    """
    Capacitance monitor for Charge simulations.

    Notes
    -----
    Records the electron and hole capacitances of the region the monitor covers, from the
    change of the electron and hole charge in that region along a voltage sweep (see
    :class:`.SteadyCapacitanceData`). The simulation must have a :class:`.VoltageBC` that
    sweeps at least two voltages, and the monitor must have a non-zero size in two dimensions
    the simulation resolves. The capacitances of the whole device are reported in
    :class:`.DeviceCharacteristics` without a monitor.

    Example
    -------
    >>> import tidy3d as td
    >>> capacitance_global_mnt = td.SteadyCapacitanceMonitor(
    ... center=(0, 0.14, 0), size=(td.inf, td.inf, 0), name="capacitance_global_mnt",
    ... )
    """

    # NOTE: for the time being supporting unstructured
    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyElectricFieldMonitor(HeatChargeMonitor):
    """
    Electric field monitor for Charge and Conduction simulations.

    Notes
    -----
    Records the electric field :math:`\\vec{E} = -\\nabla \\psi` in :math:`V/\\mu m` at each
    bias point. The monitor must have a non-zero size in two dimensions the simulation resolves.

    Example
    -------
    >>> import tidy3d as td
    >>> electric_field_monitor_z0 = td.SteadyElectricFieldMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="electric_field_z0",
    ... )
    """

    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyCurrentDensityMonitor(HeatChargeMonitor):
    """
    Current density monitor for Charge and Conduction simulations.

    Notes
    -----
    Records the current density :math:`\\vec{J}` in :math:`A/\\mu m^2` at each bias point, in
    2D and in 3D simulations alike. In a Charge simulation it is the total current density
    :math:`\\vec{J}_n + \\vec{J}_p`. The monitor must have a non-zero size in two dimensions
    the simulation resolves.

    Example
    -------
    >>> import tidy3d as td
    >>> current_density_monitor_z0 = td.SteadyCurrentDensityMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="current_density_z0",
    ... )
    """

    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyGenerationRecombinationMonitor(HeatChargeMonitor):
    """
    Generation-recombination rate monitor for Charge simulations.

    Notes
    -----
    Records the net generation-recombination rate :math:`U = R - G` in
    :math:`cm^{-3}\\,s^{-1}` that enters the carrier continuity equations, at each bias
    point, and its contribution from each mechanism. Recombination is positive and
    generation is negative. The net rate includes every mechanism active in the media of the
    simulation: Shockley-Read-Hall, Auger, radiative, band-to-band tunneling, distributed
    generation and impact ionization. Surface recombination from a
    :class:`.SurfaceRecombinationBC` acts on surfaces and is not included. See
    :class:`.SteadyGenerationRecombinationData`.

    The monitor requires a charge analysis and is not available on the legacy solver
    (``use_accelerated_solver=False``).

    Example
    -------
    >>> import tidy3d as td
    >>> generation_monitor = td.SteadyGenerationRecombinationMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="generation_z0",
    ... )
    """

    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyDopingMonitor(HeatChargeMonitor):
    """
    Doping monitor for Charge simulations.

    Notes
    -----
    Records the total donor and acceptor concentrations :math:`N_d` and :math:`N_a` in
    :math:`cm^{-3}`, which do not depend on bias. When a semiconductor medium of the
    simulation sets ``donor_ionization`` or ``acceptor_ionization``, it also records the
    ionized concentrations :math:`N_d^+` and :math:`N_a^-` that enter the Poisson equation,
    at each bias point. In media without an ionization law they equal the doping. See
    :class:`.SteadyDopingData`.

    The monitor requires a charge analysis and is not available on the legacy solver
    (``use_accelerated_solver=False``).

    Example
    -------
    >>> import tidy3d as td
    >>> doping_monitor = td.SteadyDopingMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="doping_z0",
    ... )
    """

    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SelfHeatingMonitor(HeatChargeMonitor):
    """
    Volumetric self-heating monitor for Charge and Conduction simulations.

    Notes
    -----
    Records the volumetric heat generation rate :math:`q` in :math:`W/\\mu m^3` that the
    electrical solution produces, at each bias point. In a Conduction simulation it is the
    Joule heating :math:`\\vec{J} \\cdot \\vec{E}`. In a Charge simulation it is the sum of
    Joule and recombination heating, reported as one field.

    To use the heating in a separate heat simulation, resample it with
    ``SelfHeatingData.to_spatial_data_array`` and pass it as the ``rate`` of a
    :class:`.HeatSource`. See :ref:`charge-self-heating`.

    In a Charge simulation the monitor is not available on the legacy solver
    (``use_accelerated_solver=False``).

    Example
    -------
    >>> import tidy3d as td
    >>> self_heating_monitor = td.SelfHeatingMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="self_heat",
    ... )
    """

    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )


class SteadyChargeResidualMonitor(HeatChargeMonitor):
    """
    Residual monitor for Charge simulations.

    Notes
    -----
    Records, at each bias point, the signed residual of the Poisson equation
    :math:`R_\\psi`, of the electron and hole continuity equations :math:`R_n` and
    :math:`R_p`, and of the heat equation :math:`R_T` when the analysis solves the lattice
    temperature. The Poisson and continuity residuals are dimensionless and on the scale that
    ``ChargeToleranceSpec.rel_tol`` bounds, so the points with the largest magnitude show
    where the solution is least converged. Use them to locate convergence problems.

    The heat equation residual is not normalized. It is the imbalance of the discrete heat
    equation at each mesh node, and the heat solve stops on a fixed internal tolerance rather
    than on ``rel_tol``. Compare its values with each other, to see where the temperature is
    least converged, not with the other three residuals.

    The monitor requires a charge analysis and is not available on the legacy solver
    (``use_accelerated_solver=False``).

    Example
    -------
    >>> import tidy3d as td
    >>> residual_monitor = td.SteadyChargeResidualMonitor(
    ... center=(0, 0.14, 0), size=(0.6, 0.3, 0), name="residual_z0",
    ... )
    """

    unstructured: Literal[True] = Field(
        default=True,
        title="Unstructured Grid",
        description="Return data on the original unstructured grid.",
    )
