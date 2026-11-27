.. currentmodule:: tidy3d

Monitors
----------

Monitors record steady-state charge quantities in a region at each bias point: the
electric potential, the carrier concentrations, the current density, the electric field,
the energy bands, the generation-recombination rates, the doping and ionized dopant
concentrations, the self-heating and the residual of each equation. A charge simulation
requires at least one of ``SteadyPotentialMonitor``, ``SteadyFreeCarrierMonitor``,
``SteadyCapacitanceMonitor``, ``SteadyCurrentDensityMonitor``,
``SteadyChargeResidualMonitor``, ``SteadyGenerationRecombinationMonitor``,
``SteadyDopingMonitor`` or ``SelfHeatingMonitor``. ``SteadyElectricFieldMonitor`` and
``SteadyEnergyBandMonitor`` do not satisfy this requirement on their own.

Monitor data are returned on the mesh of the solver, as a ``TriangularGridDataset`` for a
plane or a 2D simulation and as a ``TetrahedralGridDataset`` for a volume. A monitor with zero
size in at least two dimensions, counting the zero-size dimension of a 2D simulation,
covers a line or a point and returns Cartesian data.
``SteadyCapacitanceMonitor``, ``SteadyElectricFieldMonitor`` and
``SteadyCurrentDensityMonitor`` cannot cover a line or a point. To resample recorded data
onto a Cartesian grid, use ``to_spatial_data_array`` on the monitor data.
The ``voltage`` coordinate of the data holds the bias points. For a current sweep on a
:class:`CurrentBC` it holds the solved potential of the swept terminal.

``SteadyCapacitanceMonitor`` computes the capacitance from the voltage sweep, so it requires
a :class:`VoltageBC` whose source sweeps at least two voltages (``len(voltage) > 1``).

``SteadyChargeResidualMonitor``, ``SteadyGenerationRecombinationMonitor``,
``SteadyDopingMonitor`` and, in a charge simulation, ``SelfHeatingMonitor`` are not
available on the legacy solver (``use_accelerated_solver=False``). See
:ref:`charge-accelerated-only-features`.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   SteadyPotentialMonitor
   SteadyFreeCarrierMonitor
   SteadyCapacitanceMonitor
   SteadyCurrentDensityMonitor
   SteadyElectricFieldMonitor
   SteadyEnergyBandMonitor
   SteadyChargeResidualMonitor
   SteadyGenerationRecombinationMonitor
   SteadyDopingMonitor
   SelfHeatingMonitor
