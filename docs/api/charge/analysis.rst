.. currentmodule:: tidy3d

Analysis
-----------

The analysis specification sets what a charge simulation computes: the DC bias
sweep and, optionally, the small-signal AC response at a set of frequencies.
Assign it to ``HeatChargeSimulation.analysis_spec``. The isothermal variants
solve at a uniform lattice temperature. The others solve the lattice
temperature together with the charge transport, or take a prescribed
temperature field. Tolerances and convergence settings are described in
:ref:`charge-accelerated-solver`.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   SteadyChargeDCAnalysis
   IsothermalSteadyChargeDCAnalysis
   SSACAnalysis
   IsothermalSSACAnalysis

.. seealso::

   The voltage and current sources used by these analyses are documented on
   the :doc:`/api/spice` page.
