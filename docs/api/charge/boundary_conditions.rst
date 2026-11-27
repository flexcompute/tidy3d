.. currentmodule:: tidy3d

Boundary Conditions
-----------------------------

A :class:`HeatChargeBoundarySpec` pairs a condition, such as an applied voltage,
with a placement, the part of the geometry where it applies. Collect these in
``HeatChargeSimulation.boundary_spec``.

.. note::
   A charge simulation needs at least two contacts, made with
   :class:`VoltageBC` or :class:`CurrentBC`, and at least one of them must be a
   :class:`VoltageBC` to fix the potential. Entries on the same
   :class:`ChargeConductorMedium` structure with the same source count as one
   terminal. When all contacts form a single terminal, the simulation is
   rejected if that terminal is swept or carries an ``SSACVoltageSource``, and
   warns otherwise. A ``SteadyCapacitanceMonitor`` requires a :class:`VoltageBC` whose
   source sweeps an array of voltages.

Specifications
^^^^^^^^^^^^^^

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   HeatBoundarySpec
   HeatChargeBoundarySpec


Types
^^^^^^^^^^^^^^^^^

A boundary takes one of these conditions. ``VoltageBC`` and ``CurrentBC`` take
their excitation from the source classes documented on the
:doc:`/api/spice` page. ``CurrentBC`` and ``SurfaceRecombinationBC`` are
supported only by the accelerated solver. See
:ref:`charge-accelerated-only-features` for every feature the legacy solver
does not support.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   VoltageBC
   CurrentBC
   InsulatingBC
   SurfaceRecombinationBC

.. note::
   Contacts are ohmic by default. ``model="schottky_mott"`` on a
   :class:`VoltageBC` or :class:`CurrentBC` makes a Schottky contact. Its
   electron barrier follows the Schottky-Mott rule,
   :math:`\phi_{Bn} = W - \chi`, and its hole barrier is
   :math:`\phi_{Bp} = E_g - \phi_{Bn}`. Carriers cross it by thermionic
   emission. It requires ``work_function`` on the metal, and
   ``electron_affinity``, ``richardson_electron`` and ``richardson_hole`` on the
   :class:`SemiconductorMedium` it touches. Schottky contacts are supported
   only by the accelerated solver. See :class:`VoltageBC` for the model.

.. note::
   A contact whose faces all lie on insulators is a gate. It needs a
   :class:`VoltageBC`, ``work_function`` on the gate metal, and
   ``electron_affinity`` on every :class:`SemiconductorMedium`. The gate face
   sits at :math:`V - (W - \chi_\mathrm{ref})`, where
   :math:`\chi_\mathrm{ref}` is the electron affinity of the reference
   semiconductor. That is the background ``medium`` if it is a
   :class:`SemiconductorMedium`, and otherwise the semiconductor structure with
   the lowest priority, the first one in ``structures`` among equal priorities.
   Any :class:`VoltageBC` with a face on an insulator is
   supported only by the accelerated solver.

   Touching contacts must prescribe the same potential at their shared points
   and compatible small-signal drives.

Surface Recombination Models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These are the recombination models of a :class:`SurfaceRecombinationBC`.
:class:`SurfaceShockleyReedHallRecombination` applies on free surfaces,
semiconductor/insulator interfaces, junctions between regions of the same
material and ohmic contacts. A heterojunction takes
:class:`HeterojunctionSurfaceShockleyReedHallRecombination`, whose interface
trap captures carriers from both sides.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   SurfaceShockleyReedHallRecombination
   HeterojunctionSurfaceShockleyReedHallRecombination
   HeterojunctionCaptureSide

Placement
^^^^^^^^^^^^^^^^^

A placement sets where a condition applies: on an interface between structures
or mediums, on the boundary of a structure, or on the faces of the simulation
domain.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   StructureStructureInterface
   StructureBoundary
   MediumMediumInterface
   StructureSimulationBoundary
   SimulationBoundary
