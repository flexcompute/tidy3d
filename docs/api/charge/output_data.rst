.. currentmodule:: tidy3d

Output Data
-------------

The results of a charge simulation are a :class:`HeatChargeSimulationData`. It holds one
monitor data object per monitor, accessed by the monitor name, and the terminal quantities
in ``device_characteristics`` (:class:`DeviceCharacteristics`), which need no monitor.

.. important::
   A charge simulation is 2D when one component of its ``size`` is 0. It then models a
   cross-section of a device that extends infinitely along that axis. Its terminal
   quantities are then reported per micrometer of device depth:

   .. list-table::
      :header-rows: 1
      :widths: 40 30 30

      * - Quantity
        - 3D
        - 2D
      * - Current
        - :math:`\text{A}`
        - :math:`\text{A}/\mu\text{m}`
      * - Capacitance
        - :math:`\text{fF}`
        - :math:`\text{fF}/\mu\text{m}`
      * - Admittance
        - :math:`\text{S}`
        - :math:`\text{S}/\mu\text{m}`
      * - Resistance
        - :math:`\Omega`
        - :math:`\Omega \cdot \mu\text{m}`

   Multiply a 2D current, capacitance or admittance by the device depth in micrometers to
   obtain the value of the device, and divide a 2D resistance by it. Field quantities, such
   as the potential, the carrier concentrations, the electric field, the current density,
   the energy bands and the self-heating rate, have the same units in 2D and 3D.


Simulation Data
^^^^^^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   HeatChargeSimulationData


Monitor Data
^^^^^^^^^^^^

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   SteadyPotentialData
   SteadyFreeCarrierData
   SteadyEnergyBandData
   SteadyCapacitanceData
   SteadyElectricFieldData
   SteadyCurrentDensityData
   SteadyChargeResidualData
   SteadyGenerationRecombinationData
   SteadyDopingData
   SelfHeatingData

Device Data
^^^^^^^^^^^^

``DeviceCharacteristics`` holds the current-voltage, capacitance and resistance data of the
DC sweep and, for a small-signal analysis, the small-signal current, admittance and
capacitance at each bias point and frequency. The legacy solver
(``use_accelerated_solver=False``) does not return ``ac_admittance_voltage``,
``ac_capacitance_voltage``, ``ac_photocurrent_voltage`` or ``dc_convergence``.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   DeviceCharacteristics

Convergence Data
^^^^^^^^^^^^^^^^^

``device_characteristics.dc_convergence`` records, for each bias point of the DC sweep,
whether the accelerated solver converged and how the residual and the CFL number evolved.
See :ref:`charge-accelerated-solver` for how to read it.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   SteadyConvergenceData
