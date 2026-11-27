Charge |:zap:|
==============

The charge solver computes the steady-state (DC) and small-signal AC response
of semiconductor devices from the drift-diffusion equations. A charge
simulation is a :class:`HeatChargeSimulation` with the device structures and
their charge media, the boundary conditions that define the contacts, the
monitors that record fields and terminal quantities, and an analysis
specification that sets the bias sweep and the solver settings.

Charge simulations run on the accelerated solver by default. The solvers, their
tolerances, convergence troubleshooting and the list of features that the
legacy solver does not support are described in
:ref:`Solvers and convergence <charge-accelerated-solver>`.

.. toctree::
    :hidden:

    simulation
    mediums
    heterojunctions
    boundary_conditions
    source
    monitor
    analysis
    convergence
    output_data


.. include:: /api/charge/simulation.rst
.. include:: /api/charge/mediums.rst
.. include:: /api/charge/heterojunctions.rst
.. include:: /api/charge/boundary_conditions.rst
.. include:: /api/charge/source.rst
.. include:: /api/charge/monitor.rst
.. include:: /api/charge/analysis.rst

.. _charge-accelerated-solver:

.. include:: /api/charge/convergence.rst
.. include:: /api/charge/output_data.rst

.. seealso::

   Grid specifications for unstructured charge simulations are documented under :doc:`/api/mesh/discretization`.