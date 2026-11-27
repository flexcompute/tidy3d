.. currentmodule:: tidy3d

Charge Mediums
-------------------------------

A structure's ``medium.charge`` sets its electrical properties. Conductors form
contacts, insulators form dielectric regions, and a semiconductor medium carries
the doping, mobility, recombination and band models of the drift-diffusion
equations.

The :doc:`charge material library <../charge_material_library>` holds ready-made
parameter sets for common semiconductors, insulators and metals.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   ChargeConductorMedium
   ChargeInsulatorMedium
   SemiconductorMedium

   AnisotropicPermittivity

.. note::
   ``permittivity`` takes a scalar or an ``AnisotropicPermittivity`` tensor,
   given by principal values and an optional rotation. The tensor is supported
   only in charge simulations on the accelerated solver, and reflection
   ``symmetry`` is allowed only along an axis the tensor does not couple to the
   others. For a permittivity that is strongly anisotropic within the simulated
   cross-section, keep the default direct linear solver rather than
   ``linear_solver="iterative"``, which may not converge.

Mobility
^^^^^^^^^^^^^^

``SemiconductorMedium.mobility_n`` and ``mobility_p`` each take a low-field
mobility model: ``ConstantMobilityModel``, ``CaugheyThomasMobility``,
``MasettiMobility`` or ``AlloyMobility``. The electron and hole mobilities of a
medium must use the same model class. The doping-dependent models use the total
doping concentration :math:`N_d + N_a`, also when incomplete ionization is
enabled.

A high-field model, ``CanaliFieldDependence`` or
``TransferredElectronFieldDependence``, attaches to any low-field model through
``field_dependence``. ``LombardiSurfaceDependence`` attaches through
``surface_dependence`` to every low-field model except
``ConstantMobilityModel``. Each of the two must be set on both the electron and
the hole mobility of a medium, or on neither.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   ConstantMobilityModel
   CaugheyThomasMobility
   MasettiMobility
   AlloyMobility
   CanaliFieldDependence
   TransferredElectronFieldDependence
   LombardiSurfaceDependence

.. note::
   ``ConstantMobilityModel`` and ``CaugheyThomasMobility`` without a
   ``field_dependence`` or ``surface_dependence`` run on both the accelerated
   solver and the legacy solver (``use_accelerated_solver=False``). All other
   models in this section are supported only by the accelerated solver. See
   :ref:`charge-accelerated-only-features`.

Generation Recombination
^^^^^^^^^^^^^^^^^^^^^^^^^

``SemiconductorMedium.R`` lists the generation and recombination models of a
medium. ``FossumCarrierLifetime`` and ``PalankovskiQuayApproxCarrierLifetime`` set the
lifetimes of ``ShockleyReedHallRecombination``, and
``HurkxTrapAssistedTunneling`` is its ``field_enhancement``.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   AugerRecombination
   RadiativeRecombination
   ShockleyReedHallRecombination
   FossumCarrierLifetime
   PalankovskiQuayApproxCarrierLifetime
   DistributedGeneration
   HurkxDirectBandToBandTunneling
   HurkxTrapAssistedTunneling
   SelberherrImpactIonization

.. note::
   ``PalankovskiQuayApproxCarrierLifetime``, ``HurkxTrapAssistedTunneling`` and
   the ``"GradQuasiFermi"`` formulation of ``SelberherrImpactIonization`` are
   supported only by the accelerated solver. The other models in this section
   also run on the legacy solver (``use_accelerated_solver=False``). See
   :ref:`charge-accelerated-only-features`.

   Each mechanism (Shockley-Read-Hall, Auger, radiative, band-to-band tunneling
   and impact ionization) should appear at most once in a medium's ``R``. A
   mechanism listed twice warns, and only one of its entries is used. On the
   accelerated solver several ``DistributedGeneration`` entries add up. The
   legacy solver uses only the last one.


Doping
^^^^^^

These doping boxes fill the ``N_d`` and ``N_a`` lists of a
``SemiconductorMedium``. The boxes of one list add up where they overlap. All
three run on both the accelerated and the legacy solver.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   ConstantDoping
   GaussianDoping
   CustomDoping


Dopant Ionization
^^^^^^^^^^^^^^^^^

``SemiconductorMedium.donor_ionization`` and ``acceptor_ionization`` set the
incomplete ionization of the donors and acceptors. Without them the dopants are
fully ionized.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   PearsonBardeenIonization
   AltermattSchenkIonization
   MultiSiteIonization
   IonizationSite

.. note::
   Incomplete ionization is supported only by the accelerated solver. The
   ionized concentrations enter the Poisson equation and the charge neutrality
   of ohmic contacts. Mobility, lifetime and band-gap narrowing models use the
   total doping, except that a ``SlotboomBandGapNarrowing`` is
   shifted so that neutral material keeps its fitted minority-carrier density.
   ``SteadyDopingMonitor`` records the total doping and the ionized
   concentrations.


Bandgap
^^^^^^^

``SemiconductorMedium.delta_E_g`` sets the band-gap narrowing. The legacy
solver applies it differently, as the class page describes.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   SlotboomBandGapNarrowing


Effective Density Of States (DOS)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``SemiconductorMedium.N_c`` and ``N_v`` take a model of the effective density
of states. ``DualValleyEffectiveDOS`` is supported only by the accelerated solver.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   ConstantEffectiveDOS
   IsotropicEffectiveDOS
   MultiValleyEffectiveDOS
   DualValleyEffectiveDOS

Energy Bandgap
^^^^^^^^^^^^^^

``SemiconductorMedium.E_g`` takes a model of the band gap.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   ConstantEnergyBandGap
   VarshniEnergyBandGap

Charge Carrier Properties
------------------------------------

These models describe how the optical properties of a medium change with the
local carrier concentration.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   LinearChargePerturbation
   CustomChargePerturbation
