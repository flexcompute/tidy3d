.. currentmodule:: tidy3d

Charge-Heat Coupled Sources
-----------------------------

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   HeatFromElectricSource

.. _charge-self-heating:

Exporting self-heating to a heat simulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A charge simulation that does not solve the lattice temperature still computes the heat
the device generates, the sum of Joule and recombination heating. Record it with a
:class:`SelfHeatingMonitor`, select a bias point, and pass it to a separate heat simulation
as a :class:`HeatSource`::

    charge_data = web.run(charge_sim, task_name="charge")
    q = charge_data["self_heat"].to_spatial_data_array(
        bounds=device_bounds, resolution=0.01, voltage=1.0
    )
    heat_sim = td.HeatChargeSimulation(
        ...,
        sources=[td.HeatSource(rate=q, structures=["device"])],
        monitors=[temperature_monitor],
    )

A charge simulation solves a list of bias points and a heat simulation solves once, so the
bias point has to be chosen explicitly. For the same reason a
:class:`HeatFromElectricSource` is rejected in a charge simulation that does not solve the
lattice temperature. That source drives a heat simulation only from a conduction
simulation, which solves a single voltage.

``to_spatial_data_array`` resamples the field from the charge mesh onto a Cartesian grid,
and the heat solver interpolates it again onto its own mesh. Choose a ``resolution`` that
resolves the heating, which peaks at junctions and contacts. ``SelfHeatingData.total_power``
returns the total heating power, to compare with the integral of the resampled field.

The handoff is one-way. The charge simulation does not see the temperature rise. To feed
the temperature back, resample the temperature of the heat simulation with
``to_spatial_data_array``, pass it to ``SteadyChargeDCAnalysis.temperature`` and run the
charge simulation again. For a self-consistent solution in a single run, use
:class:`SteadyChargeDCAnalysis` or :class:`SSACAnalysis` without ``temperature``. They
solve the lattice temperature together with the charge transport and ignore a
:class:`HeatFromElectricSource` with a warning.

A conduction simulation records its Joule heating with the same monitor.

In a charge simulation, :class:`SelfHeatingMonitor` is not available on the legacy solver
(``use_accelerated_solver=False``).
