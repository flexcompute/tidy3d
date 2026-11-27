.. currentmodule:: tidy3d

SPICE |:electric_plug:|
===========================

Sources
----------------

These sources drive the contacts of charge and conduction simulations.
``SSACVoltageSource``, ``DCVoltageSource`` and ``GroundVoltage`` go in a
``VoltageBC``, and ``DCCurrentSource`` in a ``CurrentBC``.

.. autosummary::
   :toctree: _autosummary/
   :template: module.rst

   SSACVoltageSource
   DCVoltageSource
   GroundVoltage
   DCCurrentSource

Analysis
----------------

.. seealso::

   The charge analysis specifications (``SteadyChargeDCAnalysis``,
   ``IsothermalSteadyChargeDCAnalysis``, ``SSACAnalysis`` and
   ``IsothermalSSACAnalysis``) are documented on the :doc:`/api/charge/index`
   page under Analysis. ``ChargeToleranceSpec`` and the advice on tolerances and
   convergence are under
   :ref:`Solvers and convergence <charge-accelerated-solver>`.
