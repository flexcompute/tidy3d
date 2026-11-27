.. currentmodule:: tidy3d

Heterojunctions
---------------

An interface between two :class:`SemiconductorMedium` materials that differ in
``N_c``, ``N_v``, ``E_g`` or ``electron_affinity`` is a heterojunction. The
accelerated solver detects heterojunctions and applies the interface model
described here without further input. Media that differ only in doping keep
continuous carrier densities where they meet. So do media that differ only in
``delta_E_g``, and the simulation warns about them because the difference in
narrowing then acts as a voltage source at the interface.

Heterojunctions are supported only by the accelerated solver, as listed in
:ref:`charge-accelerated-only-features`. The legacy solver, selected with
``use_accelerated_solver=False``, ignores ``electron_affinity`` and the
Richardson constants, and treats every interface between semiconductors as
continuous.

Band alignment
^^^^^^^^^^^^^^

Band offsets follow Anderson's rule [#hj-anderson]_ from the electron
affinities :math:`\chi` (:attr:`SemiconductorMedium.electron_affinity`) and band gaps
:math:`E_g` of the two sides:

.. math::

   \Delta E_c = E_{c,2} - E_{c,1} = \chi_1 - \chi_2, \qquad
   \Delta E_v = E_{v,2} - E_{v,1} = \Delta E_c - E_{g,2} + E_{g,1}.

The electrostatic potential is continuous across the interface. The offsets
appear as steps in the band edges reported by :class:`SteadyEnergyBandMonitor`.
Band-gap narrowing (``delta_E_g``) lowers the conduction band edge and raises
the valence band edge by half the narrowing each.

An unset ``electron_affinity`` is read as 0 eV, so set it on every
semiconductor of the device. The simulation warns when one semiconductor of a
heterojunction leaves it unset, or when both leave it unset and their band gaps
differ.

Interface transport
^^^^^^^^^^^^^^^^^^^

Electrons and holes cross the interface by thermionic emission
[#hj-horio]_ [#hj-yang]_, and their densities are discontinuous there.
Tunneling through the barrier is not modeled. The net electron flux from side 1
to side 2 is

.. math::

   F_n = v_{n,1}\, n_1\, e^{-(E_{c,\max} - E_{c,1})/k_B T}
       - v_{n,2}\, n_2\, e^{-(E_{c,\max} - E_{c,2})/k_B T},
   \qquad
   v_{n,k} = \frac{A_n^* T^2}{q N_{c,k}},

where :math:`n_k` and :math:`E_{c,k}` are the electron density and conduction
band edge on side :math:`k` at the interface, and :math:`E_{c,\max}` is the
higher of the two band edges. Holes follow the same form with
:math:`e^{-(E_{v,k} - E_{v,\min})/k_B T}`, where :math:`E_{v,\min}` is the lower
of the two valence band edges, and with :math:`N_{v,k}` and :math:`A_p^*`.

With Fermi-Dirac statistics,
:math:`n_k\, e^{-(E_{c,\max} - E_{c,k})/k_B T}` becomes
:math:`N_{c,k}\, F_1(\eta_{n,k} - (E_{c,\max} - E_{c,k})/k_B T)`, where
:math:`F_1` is the Fermi-Dirac integral of order 1 and
:math:`n_k = N_{c,k}\, F_{1/2}(\eta_{n,k})`.

Both sides use one Richardson constant, so the net flux vanishes in
equilibrium. :math:`A_n^*` is the geometric mean of
:attr:`SemiconductorMedium.richardson_electron` of the two sides, and
:math:`A_p^*` that of :attr:`SemiconductorMedium.richardson_hole`.

An unset Richardson constant defaults to :math:`A_0\, m^*/m_0`, with
:math:`A_0 = 120.17\ \mathrm{A\,cm^{-2}\,K^{-2}}` and :math:`m^*` the
density-of-states mass that ``N_c``, or ``N_v`` for holes, gives at 300 K:
:math:`m^*/m_0 = \left(N_c(300\,\mathrm{K}) / 2.509 \times 10^{19}\,\mathrm{cm}^{-3}\right)^{2/3}`.

Contacts
^^^^^^^^

An ohmic contact may reach a heterojunction interface. A Schottky contact must
touch a single :class:`SemiconductorMedium`. A :class:`CurrentBC` contact that
reaches a heterojunction interface must be ohmic and must not share its
placement with a :class:`SurfaceRecombinationBC`.

Interface recombination
^^^^^^^^^^^^^^^^^^^^^^^

Recombination through traps at the heterointerface is added with a
:class:`SurfaceRecombinationBC` carrying a
:class:`HeterojunctionSurfaceShockleyReedHallRecombination`. Place it with a
:class:`StructureStructureInterface` or a :class:`MediumMediumInterface` whose
two names are the model's side names. The interface trap captures electrons and
holes from both sides, each at that side's own capture velocities, so at a
staggered interface it recombines electrons of one side with holes of the
other. A :class:`SurfaceShockleyReedHallRecombination` is rejected on a
heterojunction.

.. [#hj-anderson] R. L. Anderson, "Experiments on Ge-GaAs heterojunctions,"
   Solid-State Electron. 5(5), 341-351 (1962). DOI: 10.1016/0038-1101(62)90115-6.
.. [#hj-horio] K. Horio and H. Yanai, "Numerical modeling of heterojunctions including
   the thermionic emission mechanism at the heterojunction interface," IEEE
   Trans. Electron Devices 37(4), 1093-1098 (1990). DOI: 10.1109/16.52447.
.. [#hj-yang] K. Yang, J. R. East, and G. I. Haddad, "Numerical modeling of abrupt
   heterojunctions using a thermionic-field emission boundary condition,"
   Solid-State Electron. 36(3), 321-330 (1993).
   DOI: 10.1016/0038-1101(93)90083-3.
