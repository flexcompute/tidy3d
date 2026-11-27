***********************
Charge Material Library
***********************

.. currentmodule:: tidy3d

The charge material library holds semiconductor, insulator and metal media for charge and conduction simulations. It is indexed like the optical `material library <material_library.html>`_:

>>> from tidy3d import charge_material_library

>>> silicon = charge_material_library['cSi'].medium

>>> germanium = charge_material_library['Ge']['HighField']

>>> print(charge_material_library['cSi'].variants.keys())

An entry is a charge medium only. Combine it with an optical model when a simulation needs both:

>>> import tidy3d as td
>>> silicon = td.MultiPhysicsMedium(
...     optical=td.material_library['cSi']['Palik_LowLoss'],
...     charge=td.charge_material_library['cSi'].medium,
... )

Add doping with ``updated_copy``. A doped copy keeps the name of the library medium, and :class:`MediumMediumInterface` finds media by name, so give each doped region its own name:

>>> import tidy3d as td
>>> silicon = td.charge_material_library['cSi'].medium
>>> p_silicon = silicon.updated_copy(
...     name='Si_p', N_a=[td.ConstantDoping(concentration=1e17)]
... )
>>> n_silicon = silicon.updated_copy(
...     name='Si_n', N_d=[td.ConstantDoping(concentration=1e17)]
... )

What the entries contain
========================

Each material lists the references its values are taken from or fitted to. Values describe bulk crystal unless this page says otherwise. Real device layers can differ: carrier lifetimes change by orders of magnitude with growth and processing, and thin-film mobilities, strained band gaps and the work functions of deposited contacts differ from bulk values. Calibrate these parameters against measurements of your own devices.

Each semiconductor has two variants. ``'LowField'``, the default, has doping- and temperature-dependent mobility, Shockley-Read-Hall, radiative and Auger recombination, a temperature-dependent band gap and the electron affinity. ``'HighField'`` adds a high-field mobility for both carriers, impact ionization and trap-assisted tunneling. Only silicon has band-gap narrowing, and only silicon's ``'HighField'`` variant has band-to-band tunneling. Add either to another semiconductor with ``updated_copy``.

In ``'HighField'``, electrons in gallium arsenide and indium phosphide follow the transferred-electron law, whose drift velocity peaks and then falls. All other carriers saturate. Both laws are driven by the electric field, the default ``driving_force``. For gallium arsenide or indium phosphide devices with an n+/n or p+/p step, see the note of :class:`TransferredElectronFieldDependence`.

``'LowField'`` has no velocity saturation, which sets in near 8 kV/cm for electrons in silicon, 1.5 kV/cm in germanium, 4 kV/cm in gallium arsenide and 10 kV/cm in indium phosphide. It also has no impact ionization or tunneling, which set in above about 100 kV/cm. Use ``'HighField'`` when current flows through such fields. Below them, its extra models only add solve time.

Semiconductor media are named after the material and the variant, such as ``'cSi_LowField'`` and ``'cSi_HighField'``, so both variants can be used in one simulation. Insulators, metals and polysilicon have one variant, keyed by its main reference, and their media are named after the material key, such as ``'SiO2'`` or ``'Al'``.

Richardson constants are left unset. At a heterojunction, the accelerated solver derives them from the density-of-states mass of each medium. A Schottky contact, set with ``model='schottky_mott'`` and available only on the accelerated solver, needs ``richardson_electron`` and ``richardson_hole`` on the semiconductor it touches. Set them with ``updated_copy`` first.

``'SiO2'``, ``'Si3N4'``, ``'Al2O3'``, ``'HfO2'``, ``'TiN'`` and the polysilicon entries describe grown or deposited films. ``'Al2O3'`` is atomic-layer-deposited alumina, and ``'Sapphire'`` is the crystal. The elemental metals have the conductivity of annealed bulk metal at 300 K, except titanium, whose value is at 273 K.

Alloys are not included. :class:`AlloyMobility` interpolates the mobility between two :class:`CaugheyThomasMobility` end members. The band gap, densities of states and electron affinity of the alloy have to be set separately.

.. note::

   The legacy solver, selected with ``use_accelerated_solver=False``, runs none of the semiconductors on this page and rejects ``'Sapphire'``. See :ref:`charge-accelerated-only-features`.


Aluminum ("Al")
===============

.. table::
   :widths: auto

   ============================== ============================== =========================================================== ===========
   Variant                        Medium                         Parameters at 300 K                                         Reference
   ============================== ============================== =========================================================== ===========
   ``'Michaelson1977'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 36.6 S/:math:`{\mu}m`, :math:`W` = 4.28 eV [1][2]
   ============================== ============================== =========================================================== ===========

Examples:

>>> medium = charge_material_library['Al']['Michaelson1977']

References:

#. \H. B. Michaelson. The work function of the elements and its periodicity, J. Appl. Phys. 48, 4729-4733 (1977) `[doi] <https://doi.org/10.1063/1.323539>`__
#. \P. D. Desai, H. M. James, and C. Y. Ho. Electrical resistivity of aluminum and manganese, J. Phys. Chem. Ref. Data 13, 1131-1172 (1984) `[doi] <https://doi.org/10.1063/1.555725>`__

Alumina ("Al2O3")
=================

.. table::
   :widths: auto

   ==================================== ============================== =========================== ===========
   Variant                              Medium                         Parameters at 300 K         Reference
   ==================================== ============================== =========================== ===========
   ``'RobertsonWallace2015'`` (default) :class:`ChargeInsulatorMedium` :math:`\varepsilon_r` = 8.0 [1]
   ==================================== ============================== =========================== ===========

Examples:

>>> medium = charge_material_library['Al2O3']['RobertsonWallace2015']

References:

#. \J. Robertson and R. M. Wallace. High-K materials and metal gates for CMOS applications, Mater. Sci. Eng. R 88, 1-41 (2015) `[doi] <https://doi.org/10.1016/j.mser.2014.11.001>`__

Gold ("Au")
===========

.. table::
   :widths: auto

   ============================== ============================== ======================================================== ===========
   Variant                        Medium                         Parameters at 300 K                                      Reference
   ============================== ============================== ======================================================== ===========
   ``'Michaelson1977'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 44 S/:math:`{\mu}m`, :math:`W` = 5.1 eV [1][2]
   ============================== ============================== ======================================================== ===========

Examples:

>>> medium = charge_material_library['Au']['Michaelson1977']

References:

#. \H. B. Michaelson. The work function of the elements and its periodicity, J. Appl. Phys. 48, 4729-4733 (1977) `[doi] <https://doi.org/10.1063/1.323539>`__
#. \R. A. Matula. Electrical resistivity of copper, gold, palladium, and silver, J. Phys. Chem. Ref. Data 8, 1147-1298 (1979) `[doi] <https://doi.org/10.1063/1.555614>`__

Silicon (Crystalline) ("cSi")
=============================

.. table::
   :widths: auto

   ======================== ============================ ======================================================================================================================================================================================================================= ===========================================================================
   Variant                  Medium                       Parameters at 300 K                                                                                                                                                                                                     Reference
   ======================== ============================ ======================================================================================================================================================================================================================= ===========================================================================
   ``'LowField'`` (default) :class:`SemiconductorMedium` :math:`\varepsilon_r` = 11.7, :math:`E_g` = 1.125 eV, :math:`n_i` = :math:`9.60 \times 10^{9}` cm :sup:`-3`, Masetti mobility                                                                                           [1][2][3][4][5][6][7][8][9][10][11][12][13][14][15][16]
   ``'HighField'``          :class:`SemiconductorMedium` :math:`\varepsilon_r` = 11.7, :math:`E_g` = 1.125 eV, :math:`n_i` = :math:`9.60 \times 10^{9}` cm :sup:`-3`, Masetti mobility + velocity saturation, impact ionization, trap-assisted tunneling, band-to-band tunneling [1][2][3][4][5][6][7][8][9][10][11][12][13][14][15][16][17][18][19][20][21]
   ======================== ============================ ======================================================================================================================================================================================================================= ===========================================================================

.. note::

   ``material_library['cSi']['Si_MultiPhysics']`` carries a different silicon charge model. Its constant 1.11 eV band gap and constant densities of states give an intrinsic density of :math:`1.41 \times 10^{10}` cm :sup:`-3` at 300 K. ``charge_material_library['cSi']`` gives :math:`9.60 \times 10^{9}` cm :sup:`-3`, close to the :math:`9.65 \times 10^{9}` cm :sup:`-3` that Altermatt et al. recommend.

Examples:

>>> medium = charge_material_library['cSi']['LowField']

>>> medium = charge_material_library['cSi']['HighField']

References:

#. \R. Couderc, M. Amara, and M. Lemiti. Reassessment of the intrinsic carrier density temperature dependence in crystalline silicon, J. Appl. Phys. 115, 093705 (2014) `[doi] <https://doi.org/10.1063/1.4867776>`__
#. \P. P. Altermatt, A. Schenk, F. Geelhaar, and G. Heiser. Reassessment of the intrinsic carrier density in crystalline silicon in view of band-gap narrowing, J. Appl. Phys. 93, 1598-1604 (2003) `[doi] <https://doi.org/10.1063/1.1529297>`__
#. \C. D. Thurmond. The standard thermodynamic functions for the formation of electrons and holes in Ge, Si, GaAs, and GaP, J. Electrochem. Soc. 122, 1133-1141 (1975) `[doi] <https://doi.org/10.1149/1.2134410>`__
#. \Y. P. Varshni. Temperature dependence of the energy gap in semiconductors, Physica 34, 149-154 (1967) `[doi] <https://doi.org/10.1016/0031-8914(67)90062-6>`__
#. \W. C. Dunlap and R. L. Watters. Direct measurement of the dielectric constants of silicon and germanium, Phys. Rev. 92, 1396-1397 (1953) `[doi] <https://doi.org/10.1103/PhysRev.92.1396>`__
#. \G. Masetti, M. Severi, and S. Solmi. Modeling of carrier mobility against carrier concentration in arsenic-, phosphorus-, and boron-doped silicon, IEEE Trans. Electron Devices 30, 764-769 (1983) `[doi] <https://doi.org/10.1109/T-ED.1983.21207>`__
#. \W. R. Thurber, R. L. Mattis, Y. M. Liu, and J. J. Filliben. The relationship between resistivity and dopant density for phosphorus- and boron-doped silicon, NBS Special Publication 400-64 (1981) `[doi] <https://doi.org/10.6028/NBS.SP.400-64>`__ `[url] <https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-64.pdf>`__
#. \C. Lombardi, S. Manzini, A. Saporito, and M. Vanzi. A physically based mobility model for numerical simulation of nonplanar devices, IEEE Trans. Comput.-Aided Des. 7, 1164-1171 (1988) `[doi] <https://doi.org/10.1109/43.9186>`__
#. \D. B. M. Klaassen, J. W. Slotboom, and H. C. de Graaff. Unified apparent bandgap narrowing in n- and p-type silicon, Solid-State Electron. 35, 125-129 (1992) `[doi] <https://doi.org/10.1016/0038-1101(92)90051-D>`__
#. \H. T. Nguyen, S. C. Baker-Finch, and D. Macdonald. Temperature dependence of the radiative recombination coefficient in crystalline silicon from spectral photoluminescence, Appl. Phys. Lett. 104, 112105 (2014) `[doi] <https://doi.org/10.1063/1.4869295>`__
#. \T. Niewelt, B. Steinhauser, A. Richter, B. Veith-Wolf, A. Fell, B. Hammann, N. E. Grant, L. Black, J. Tan, A. Youssef, J. D. Murphy, J. Schmidt, M. C. Schubert, and S. W. Glunz. Reassessment of the intrinsic bulk recombination in crystalline silicon, Sol. Energy Mater. Sol. Cells 235, 111467 (2022) `[doi] <https://doi.org/10.1016/j.solmat.2021.111467>`__
#. \L. E. Black and D. H. Macdonald. On the quantification of Auger recombination in crystalline silicon, Sol. Energy Mater. Sol. Cells 234, 111428 (2022) `[doi] <https://doi.org/10.1016/j.solmat.2021.111428>`__
#. \J. Dziewior and W. Schmid. Auger coefficients for highly doped and highly excited silicon, Appl. Phys. Lett. 31, 346-348 (1977) `[doi] <https://doi.org/10.1063/1.89694>`__
#. \V. Palankovski and R. Quay. Analysis and Simulation of Heterostructure Devices, Springer (2004), Table 3.38 `[doi] <https://doi.org/10.1007/978-3-7091-0560-3>`__
#. \J. G. Fossum and D. S. Lee. A physical model for the dependence of carrier lifetime on doping density in nondegenerate silicon, Solid-State Electron. 25, 741-747 (1982) `[doi] <https://doi.org/10.1016/0038-1101(82)90203-9>`__
#. \Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical properties of silicon, germanium, gallium arsenide and indium phosphide `[url] <http://www.ioffe.ru/SVA/NSM/Semicond/>`__
#. \C. Canali, G. Majni, R. Minder, and G. Ottaviani. Electron and hole drift velocity measurements in silicon and their empirical relation to electric field and temperature, IEEE Trans. Electron Devices 22, 1045-1047 (1975) `[doi] <https://doi.org/10.1109/T-ED.1975.18267>`__
#. \C. Jacoboni, C. Canali, G. Ottaviani, and A. Alberigi Quaranta. A review of some charge transport properties of silicon, Solid-State Electron. 20, 77-89 (1977) `[doi] <https://doi.org/10.1016/0038-1101(77)90054-5>`__
#. \R. van Overstraeten and H. de Man. Measurement of the ionization rates in diffused silicon p-n junctions, Solid-State Electron. 13, 583-608 (1970) `[doi] <https://doi.org/10.1016/0038-1101(70)90139-5>`__
#. \W. Riegler and P. Windischhofer. Time resolution and efficiency of SPADs and SiPMs for photons and charged particles, Nucl. Instrum. Methods Phys. Res. A 1003, 165265 (2021) `[doi] <https://doi.org/10.1016/j.nima.2021.165265>`__ `[url] <https://arxiv.org/abs/2102.00091>`__
#. \G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers. A new recombination model for device simulation including tunneling, IEEE Trans. Electron Devices 39, 331-338 (1992) `[doi] <https://doi.org/10.1109/16.121690>`__

Copper ("Cu")
=============

.. table::
   :widths: auto

   ============================== ============================== ========================================================= ===========
   Variant                        Medium                         Parameters at 300 K                                       Reference
   ============================== ============================== ========================================================= ===========
   ``'Michaelson1977'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 58 S/:math:`{\mu}m`, :math:`W` = 4.65 eV [1][2]
   ============================== ============================== ========================================================= ===========

Examples:

>>> medium = charge_material_library['Cu']['Michaelson1977']

References:

#. \H. B. Michaelson. The work function of the elements and its periodicity, J. Appl. Phys. 48, 4729-4733 (1977) `[doi] <https://doi.org/10.1063/1.323539>`__
#. \R. A. Matula. Electrical resistivity of copper, gold, palladium, and silver, J. Phys. Chem. Ref. Data 8, 1147-1298 (1979) `[doi] <https://doi.org/10.1063/1.555614>`__

Gallium Arsenide ("GaAs")
=========================

.. table::
   :widths: auto

   ======================== ============================ ===================================================================================================================================================================================================================================== ===============================================================
   Variant                  Medium                       Parameters at 300 K                                                                                                                                                                                                                   Reference
   ======================== ============================ ===================================================================================================================================================================================================================================== ===============================================================
   ``'LowField'`` (default) :class:`SemiconductorMedium` :math:`\varepsilon_r` = 12.9, :math:`E_g` = 1.422 eV, :math:`n_i` = :math:`2.32 \times 10^{6}` cm :sup:`-3`, Caughey-Thomas mobility                                                                                                  [1][2][3][4][5][6][7][8][9][10]
   ``'HighField'``          :class:`SemiconductorMedium` :math:`\varepsilon_r` = 12.9, :math:`E_g` = 1.422 eV, :math:`n_i` = :math:`2.32 \times 10^{6}` cm :sup:`-3`, Caughey-Thomas mobility + transferred-electron velocity, velocity saturation, impact ionization, trap-assisted tunneling [1][2][3][4][5][6][7][8][9][10][11][12][13][14][15][16][17][18]
   ======================== ============================ ===================================================================================================================================================================================================================================== ===============================================================

.. note::

   The Shockley-Read-Hall lifetimes are 3 :math:`{\mu}s` for holes and 5.7 ns for electrons. With a hole lifetime this long, radiative recombination sets the hole lifetime in n-type layers. The electron lifetime is the trap-limited value measured in p-type layers.

Examples:

>>> medium = charge_material_library['GaAs']['LowField']

>>> medium = charge_material_library['GaAs']['HighField']

References:

#. \I. Vurgaftman, J. R. Meyer, and L. R. Ram-Mohan. Band parameters for III-V compound semiconductors and their alloys, J. Appl. Phys. 89, 5815-5875 (2001) `[doi] <https://doi.org/10.1063/1.1368156>`__
#. \Y. P. Varshni. Temperature dependence of the energy gap in semiconductors, Physica 34, 149-154 (1967) `[doi] <https://doi.org/10.1016/0031-8914(67)90062-6>`__
#. \D. M. Caughey and R. E. Thomas. Carrier mobilities in silicon empirically related to doping and field, Proc. IEEE 55, 2192-2193 (1967) `[doi] <https://doi.org/10.1109/PROC.1967.6123>`__
#. \V. Palankovski. Simulation of Heterojunction Bipolar Transistors, Dissertation, Technische Universitat Wien (2000) `[url] <https://www.iue.tuwien.ac.at/phd/palankovski/>`__
#. \M. Sotoodeh, A. H. Khalid, and A. A. Rezazadeh. Empirical low-field mobility model for III-V compounds applicable in device simulation codes, J. Appl. Phys. 87, 2890-2900 (2000) `[doi] <https://doi.org/10.1063/1.372274>`__
#. \A. W. Walker, S. Heckelmann, C. Karcher, O. Hohn, C. Went, M. Niemeyer, A. W. Bett, and D. Lackner. Nonradiative lifetime extraction using power-dependent relative photoluminescence of III-V semiconductor double-heterostructures, J. Appl. Phys. 119, 155702 (2016) `[doi] <https://doi.org/10.1063/1.4945772>`__
#. \G. B. Lush, H. F. MacMillan, B. M. Keyes, D. H. Levi, M. R. Melloch, R. K. Ahrenkiel, and M. S. Lundstrom. A study of minority carrier lifetime versus doping concentration in n-type GaAs grown by metalorganic chemical vapor deposition, J. Appl. Phys. 72, 1436-1442 (1992) `[doi] <https://doi.org/10.1063/1.351704>`__
#. \M. Niemeyer, P. Kleinschmidt, A. W. Walker, L. E. Mundt, C. Timm, R. Lang, T. Hannappel, and D. Lackner. Measurement of the non-radiative minority recombination lifetime and the effective radiative recombination coefficient in GaAs, AIP Adv. 9, 045034 (2019) `[doi] <https://doi.org/10.1063/1.5051709>`__
#. \U. Strauss, W. W. Ruhle, and K. Kohler. Auger recombination in intrinsic GaAs, Appl. Phys. Lett. 62, 55-57 (1993) `[doi] <https://doi.org/10.1063/1.108817>`__
#. \Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical properties of silicon, germanium, gallium arsenide and indium phosphide `[url] <http://www.ioffe.ru/SVA/NSM/Semicond/>`__
#. \J. J. Barnes, R. J. Lomax, and G. I. Haddad. Finite-element simulation of GaAs MESFET's with lateral doping profiles and submicron gates, IEEE Trans. Electron Devices 23, 1042-1048 (1976) `[doi] <https://doi.org/10.1109/T-ED.1976.18533>`__
#. \R. Quay, C. Moglestue, V. Palankovski, and S. Selberherr. A temperature dependent model for the saturation velocity in semiconductor materials, Mater. Sci. Semicond. Process. 3, 149-155 (2000) `[doi] <https://doi.org/10.1016/S1369-8001(00)00015-9>`__
#. \J. S. Blakemore. Semiconducting and other major properties of gallium arsenide, J. Appl. Phys. 53, R123-R181 (1982) `[doi] <https://doi.org/10.1063/1.331665>`__
#. \C. Canali, G. Majni, R. Minder, and G. Ottaviani. Electron and hole drift velocity measurements in silicon and their empirical relation to electric field and temperature, IEEE Trans. Electron Devices 22, 1045-1047 (1975) `[doi] <https://doi.org/10.1109/T-ED.1975.18267>`__
#. \V. L. Dalal, A. B. Dreeben, and A. Triano. Temperature dependence of hole velocity in p-GaAs, J. Appl. Phys. 42, 2864-2867 (1971) `[doi] <https://doi.org/10.1063/1.1660641>`__
#. \G. E. Bulman, V. M. Robbins, and G. E. Stillman. The determination of impact ionization coefficients in (100) gallium arsenide using avalanche noise and photocurrent multiplication measurements, IEEE Trans. Electron Devices 32, 2454-2466 (1985) `[doi] <https://doi.org/10.1109/T-ED.1985.22295>`__
#. \S. A. Plimmer, J. P. R. David, and D. S. Ong. The merits and limitations of local impact ionization theory, IEEE Trans. Electron Devices 47, 1080-1088 (2000) `[doi] <https://doi.org/10.1109/16.841244>`__
#. \G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers. A new recombination model for device simulation including tunneling, IEEE Trans. Electron Devices 39, 331-338 (1992) `[doi] <https://doi.org/10.1109/16.121690>`__

Germanium ("Ge")
================

.. table::
   :widths: auto

   ======================== ============================ ======================================================================================================================================================================================================== ===================================================
   Variant                  Medium                       Parameters at 300 K                                                                                                                                                                                      Reference
   ======================== ============================ ======================================================================================================================================================================================================== ===================================================
   ``'LowField'`` (default) :class:`SemiconductorMedium` :math:`\varepsilon_r` = 16.2, :math:`E_g` = 0.6634 eV, :math:`n_i` = :math:`1.92 \times 10^{13}` cm :sup:`-3`, Caughey-Thomas mobility                                                                   [1][2][3][4][5][6][7][8][9][10]
   ``'HighField'``          :class:`SemiconductorMedium` :math:`\varepsilon_r` = 16.2, :math:`E_g` = 0.6634 eV, :math:`n_i` = :math:`1.92 \times 10^{13}` cm :sup:`-3`, Caughey-Thomas mobility + velocity saturation, impact ionization, trap-assisted tunneling [1][2][3][4][5][6][7][8][9][10][11][12][13][14][15]
   ======================== ============================ ======================================================================================================================================================================================================== ===================================================

.. note::

   The Shockley-Read-Hall lifetimes, 1 ns for both carriers, are those of epitaxial germanium on silicon, where the defective interface limits them to the 0.4 to 2.6 ns measured in such films. They grow with film thickness. Bulk germanium of high purity reaches about 1 ms, so raise ``tau_n`` and ``tau_p`` to model bulk material. The band gap is that of unstrained germanium. Germanium grown on silicon is under a small tensile strain that narrows its band gap.

Examples:

>>> medium = charge_material_library['Ge']['LowField']

>>> medium = charge_material_library['Ge']['HighField']

References:

#. \G. Dresselhaus, A. F. Kip, and C. Kittel. Cyclotron resonance of electrons and holes in silicon and germanium crystals, Phys. Rev. 98, 368-384 (1955) `[doi] <https://doi.org/10.1103/PhysRev.98.368>`__
#. \C. D. Thurmond. The standard thermodynamic functions for the formation of electrons and holes in Ge, Si, GaAs, and GaP, J. Electrochem. Soc. 122, 1133-1141 (1975) `[doi] <https://doi.org/10.1149/1.2134410>`__
#. \Y. P. Varshni. Temperature dependence of the energy gap in semiconductors, Physica 34, 149-154 (1967) `[doi] <https://doi.org/10.1016/0031-8914(67)90062-6>`__
#. \D. M. Caughey and R. E. Thomas. Carrier mobilities in silicon empirically related to doping and field, Proc. IEEE 55, 2192-2193 (1967) `[doi] <https://doi.org/10.1109/PROC.1967.6123>`__
#. \J. Menendez, C. Xu, and J. Kouvetakis. Consistent optical and electrical determination of carrier concentrations for the accurate modeling of the transport properties of n-type Ge, Mater. Sci. Semicond. Process. 164, 107596 (2023) `[doi] <https://doi.org/10.1016/j.mssp.2023.107596>`__ `[url] <https://arxiv.org/abs/2304.04815>`__
#. \F. J. Morin. Lattice-scattering mobility in germanium, Phys. Rev. 93, 62-63 (1954) `[doi] <https://doi.org/10.1103/PhysRev.93.62>`__
#. \R. Geiger, J. Frigerio, M. J. Suess, D. Chrastina, G. Isella, R. Spolenak, J. Faist, and H. Sigg. Excess carrier lifetimes in Ge layers on Si, Appl. Phys. Lett. 104, 062106 (2014) `[doi] <https://doi.org/10.1063/1.4865237>`__
#. \P. Martin, A. Cano, I. Garcia, and I. Rey-Stolle. Review of intrinsic vs. extrinsic recombination in germanium thermophotovoltaic converters, Sol. Energy Mater. Sol. Cells 291, 113741 (2025) `[doi] <https://doi.org/10.1016/j.solmat.2025.113741>`__
#. \R. Conradt and J. Aengenheister. Minority carrier lifetime in highly doped Ge, Solid State Commun. 10, 321-323 (1972) `[doi] <https://doi.org/10.1016/0038-1098(72)90016-6>`__
#. \Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical properties of silicon, germanium, gallium arsenide and indium phosphide `[url] <http://www.ioffe.ru/SVA/NSM/Semicond/>`__
#. \C. Canali, G. Majni, R. Minder, and G. Ottaviani. Electron and hole drift velocity measurements in silicon and their empirical relation to electric field and temperature, IEEE Trans. Electron Devices 22, 1045-1047 (1975) `[doi] <https://doi.org/10.1109/T-ED.1975.18267>`__
#. \L. J. Bradley, A. B. Horsfall, and A. Dyson. Modeling the key material properties of germanium for device simulation in cryogenic environments, IEEE Trans. Electron Devices 67, 4099-4104 (2020) `[doi] <https://doi.org/10.1109/TED.2020.3018097>`__
#. \E. J. Ryder. Mobility of holes and electrons in high electric fields, Phys. Rev. 90, 766-769 (1953) `[doi] <https://doi.org/10.1103/PhysRev.90.766>`__
#. \T. Mikawa, S. Kagawa, T. Kaneda, Y. Toyama, and O. Mikami. Crystal orientation dependence of ionization rates in germanium, Appl. Phys. Lett. 37, 387-389 (1980) `[doi] <https://doi.org/10.1063/1.91932>`__
#. \G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers. A new recombination model for device simulation including tunneling, IEEE Trans. Electron Devices 39, 331-338 (1992) `[doi] <https://doi.org/10.1109/16.121690>`__

Hafnium Oxide ("HfO2")
======================

.. table::
   :widths: auto

   ==================================== ============================== ============================ ===========
   Variant                              Medium                         Parameters at 300 K          Reference
   ==================================== ============================== ============================ ===========
   ``'RobertsonWallace2015'`` (default) :class:`ChargeInsulatorMedium` :math:`\varepsilon_r` = 25.0 [1]
   ==================================== ============================== ============================ ===========

Examples:

>>> medium = charge_material_library['HfO2']['RobertsonWallace2015']

References:

#. \J. Robertson and R. M. Wallace. High-K materials and metal gates for CMOS applications, Mater. Sci. Eng. R 88, 1-41 (2015) `[doi] <https://doi.org/10.1016/j.mser.2014.11.001>`__

Indium Phosphide ("InP")
========================

.. table::
   :widths: auto

   ======================== ============================ ====================================================================================================================================================================================================================================== ===================================================================
   Variant                  Medium                       Parameters at 300 K                                                                                                                                                                                                                    Reference
   ======================== ============================ ====================================================================================================================================================================================================================================== ===================================================================
   ``'LowField'`` (default) :class:`SemiconductorMedium` :math:`\varepsilon_r` = 12.56, :math:`E_g` = 1.353 eV, :math:`n_i` = :math:`1.14 \times 10^{7}` cm :sup:`-3`, Caughey-Thomas mobility                                                                                                  [1][2][3][4][5][6][7][8][9][10][11]
   ``'HighField'``          :class:`SemiconductorMedium` :math:`\varepsilon_r` = 12.56, :math:`E_g` = 1.353 eV, :math:`n_i` = :math:`1.14 \times 10^{7}` cm :sup:`-3`, Caughey-Thomas mobility + transferred-electron velocity, velocity saturation, impact ionization, trap-assisted tunneling [1][2][3][4][5][6][7][8][9][10][11][12][13][14][15][16][17][18][19]
   ======================== ============================ ====================================================================================================================================================================================================================================== ===================================================================

.. note::

   The Shockley-Read-Hall lifetimes are those of pure material, 3 :math:`{\mu}s` for holes and 2 ns for electrons. With these, radiative recombination sets the hole lifetime in n-type layers. Doped n-type indium phosphide recombines through traps faster, so lower ``tau_p`` to model it.

Examples:

>>> medium = charge_material_library['InP']['LowField']

>>> medium = charge_material_library['InP']['HighField']

References:

#. \I. Vurgaftman, J. R. Meyer, and L. R. Ram-Mohan. Band parameters for III-V compound semiconductors and their alloys, J. Appl. Phys. 89, 5815-5875 (2001) `[doi] <https://doi.org/10.1063/1.1368156>`__
#. \L. G. Meiners. Temperature dependence of the dielectric constant of InP, J. Appl. Phys. 59, 1611-1613 (1986) `[doi] <https://doi.org/10.1063/1.336472>`__
#. \Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical properties of silicon, germanium, gallium arsenide and indium phosphide `[url] <http://www.ioffe.ru/SVA/NSM/Semicond/>`__
#. \Y. P. Varshni. Temperature dependence of the energy gap in semiconductors, Physica 34, 149-154 (1967) `[doi] <https://doi.org/10.1016/0031-8914(67)90062-6>`__
#. \T. E. Fischer. Photoelectric emission and work function of InP, Phys. Rev. 142, 519-523 (1966) `[doi] <https://doi.org/10.1103/PhysRev.142.519>`__
#. \D. M. Caughey and R. E. Thomas. Carrier mobilities in silicon empirically related to doping and field, Proc. IEEE 55, 2192-2193 (1967) `[doi] <https://doi.org/10.1109/PROC.1967.6123>`__
#. \M. Sotoodeh, A. H. Khalid, and A. A. Rezazadeh. Empirical low-field mobility model for III-V compounds applicable in device simulation codes, J. Appl. Phys. 87, 2890-2900 (2000) `[doi] <https://doi.org/10.1063/1.372274>`__
#. \M. Sotoodeh. Design, characterisation, and numerical simulation of double heterojunction bipolar transistors for microwave power applications, PhD thesis, King's College London (2000) `[url] <https://discovery.ucl.ac.uk/id/eprint/10100789/>`__
#. \D. A. Anderson, N. Apsley, P. Davies, and P. L. Giles. Compensation in heavily doped n-type InP and GaAs, J. Appl. Phys. 58, 3059-3067 (1985) `[doi] <https://doi.org/10.1063/1.335831>`__
#. \J. D. Wiley. Mobility of holes in III-V compounds, Semiconductors and Semimetals 10, 91-174 (1975) `[doi] <https://doi.org/10.1016/S0080-8784(08)60332-4>`__
#. \A. Liu and Y. Rosenwaks. Excess carriers lifetime in InP single crystals: radiative versus nonradiative recombination, J. Appl. Phys. 86, 430-437 (1999) `[doi] <https://doi.org/10.1063/1.370748>`__
#. \J. J. Barnes, R. J. Lomax, and G. I. Haddad. Finite-element simulation of GaAs MESFET's with lateral doping profiles and submicron gates, IEEE Trans. Electron Devices 23, 1042-1048 (1976) `[doi] <https://doi.org/10.1109/T-ED.1976.18533>`__
#. \V. Palankovski. Simulation of Heterojunction Bipolar Transistors, Dissertation, Technische Universitat Wien (2000) `[url] <https://www.iue.tuwien.ac.at/phd/palankovski/>`__
#. \R. Quay, C. Moglestue, V. Palankovski, and S. Selberherr. A temperature dependent model for the saturation velocity in semiconductor materials, Mater. Sci. Semicond. Process. 3, 149-155 (2000) `[doi] <https://doi.org/10.1016/S1369-8001(00)00015-9>`__
#. \D. K. Hamilton. Measurements of the velocity-field characteristic of indium phosphide, D.Phil. thesis, University of Oxford (1979) `[url] <https://ora.ox.ac.uk/objects/uuid:4822e76e-9bbc-45ee-9d20-af464e36645b>`__
#. \C. Canali, G. Majni, R. Minder, and G. Ottaviani. Electron and hole drift velocity measurements in silicon and their empirical relation to electric field and temperature, IEEE Trans. Electron Devices 22, 1045-1047 (1975) `[doi] <https://doi.org/10.1109/T-ED.1975.18267>`__
#. \L. W. Cook, G. E. Bulman, and G. E. Stillman. Electron and hole impact ionization coefficients in InP determined by photomultiplication measurements, Appl. Phys. Lett. 40, 589-591 (1982) `[doi] <https://doi.org/10.1063/1.93190>`__
#. \J. S. Cheong, M. M. Hayat, X. Zhou, and J. P. R. David. Relating the experimental ionization coefficients in semiconductors to the nonlocal ionization coefficients, IEEE Trans. Electron Devices 62, 1946-1952 (2015) `[doi] <https://doi.org/10.1109/TED.2015.2422789>`__
#. \G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers. A new recombination model for device simulation including tunneling, IEEE Trans. Electron Devices 39, 331-338 (1992) `[doi] <https://doi.org/10.1109/16.121690>`__

Polysilicon (n+) ("PolySi_n")
=============================

.. table::
   :widths: auto

   ====================== ============================== ============================================================ ===========
   Variant                Medium                         Parameters at 300 K                                          Reference
   ====================== ============================== ============================================================ ===========
   ``'Lu1981'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 0.029 S/:math:`{\mu}m`, :math:`W` = 4.05 eV [1][2][3]
   ====================== ============================== ============================================================ ===========

Examples:

>>> medium = charge_material_library['PolySi_n']['Lu1981']

References:

#. \Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical properties of silicon, germanium, gallium arsenide and indium phosphide `[url] <http://www.ioffe.ru/SVA/NSM/Semicond/>`__
#. \C. D. Thurmond. The standard thermodynamic functions for the formation of electrons and holes in Ge, Si, GaAs, and GaP, J. Electrochem. Soc. 122, 1133-1141 (1975) `[doi] <https://doi.org/10.1149/1.2134410>`__
#. \N. C.-C. Lu, L. Gerzberg, C.-Y. Lu, and J. D. Meindl. Modeling and optimization of monolithic polycrystalline silicon resistors, IEEE Trans. Electron Devices 28, 818-830 (1981) `[doi] <https://doi.org/10.1109/T-ED.1981.20437>`__

Polysilicon (p+) ("PolySi_p")
=============================

.. table::
   :widths: auto

   ====================== ============================== =========================================================== ===========
   Variant                Medium                         Parameters at 300 K                                         Reference
   ====================== ============================== =========================================================== ===========
   ``'Lu1981'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 0.02 S/:math:`{\mu}m`, :math:`W` = 5.17 eV [1][2][3]
   ====================== ============================== =========================================================== ===========

Examples:

>>> medium = charge_material_library['PolySi_p']['Lu1981']

References:

#. \Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical properties of silicon, germanium, gallium arsenide and indium phosphide `[url] <http://www.ioffe.ru/SVA/NSM/Semicond/>`__
#. \C. D. Thurmond. The standard thermodynamic functions for the formation of electrons and holes in Ge, Si, GaAs, and GaP, J. Electrochem. Soc. 122, 1133-1141 (1975) `[doi] <https://doi.org/10.1149/1.2134410>`__
#. \N. C.-C. Lu, L. Gerzberg, C.-Y. Lu, and J. D. Meindl. Modeling and optimization of monolithic polycrystalline silicon resistors, IEEE Trans. Electron Devices 28, 818-830 (1981) `[doi] <https://doi.org/10.1109/T-ED.1981.20437>`__

Sapphire ("Sapphire")
=====================

.. table::
   :widths: auto

   ============================== ============================== ============================================== ===========
   Variant                        Medium                         Parameters at 300 K                            Reference
   ============================== ============================== ============================================== ===========
   ``'Fontanella1974'`` (default) :class:`ChargeInsulatorMedium` :math:`\varepsilon_r` = (9.395, 9.395, 11.589) [1]
   ============================== ============================== ============================================== ===========

.. note::

   Sapphire is uniaxial, with its c axis along z. For a substrate cut other than c-plane, set the ``rotation`` of its :class:`AnisotropicPermittivity`. Conduction simulations accept only a scalar permittivity, so they reject this entry.

Examples:

>>> medium = charge_material_library['Sapphire']['Fontanella1974']

References:

#. \J. Fontanella, C. Andeen, and D. Schuele. Low-frequency dielectric constants of alpha-quartz, sapphire, MgF2, and MgO, J. Appl. Phys. 45, 2852-2854 (1974) `[doi] <https://doi.org/10.1063/1.1663690>`__

Silicon Nitride ("Si3N4")
=========================

.. table::
   :widths: auto

   ==================================== ============================== =========================== ===========
   Variant                              Medium                         Parameters at 300 K         Reference
   ==================================== ============================== =========================== ===========
   ``'RobertsonWallace2015'`` (default) :class:`ChargeInsulatorMedium` :math:`\varepsilon_r` = 7.0 [1]
   ==================================== ============================== =========================== ===========

Examples:

>>> medium = charge_material_library['Si3N4']['RobertsonWallace2015']

References:

#. \J. Robertson and R. M. Wallace. High-K materials and metal gates for CMOS applications, Mater. Sci. Eng. R 88, 1-41 (2015) `[doi] <https://doi.org/10.1016/j.mser.2014.11.001>`__

Silicon Dioxide ("SiO2")
========================

.. table::
   :widths: auto

   ==================================== ============================== =========================== ===========
   Variant                              Medium                         Parameters at 300 K         Reference
   ==================================== ============================== =========================== ===========
   ``'RobertsonWallace2015'`` (default) :class:`ChargeInsulatorMedium` :math:`\varepsilon_r` = 3.9 [1]
   ==================================== ============================== =========================== ===========

Examples:

>>> medium = charge_material_library['SiO2']['RobertsonWallace2015']

References:

#. \J. Robertson and R. M. Wallace. High-K materials and metal gates for CMOS applications, Mater. Sci. Eng. R 88, 1-41 (2015) `[doi] <https://doi.org/10.1016/j.mser.2014.11.001>`__

Titanium ("Ti")
===============

.. table::
   :widths: auto

   ============================== ============================== =========================================================== ===========
   Variant                        Medium                         Parameters at 300 K                                         Reference
   ============================== ============================== =========================================================== ===========
   ``'Michaelson1977'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 2.56 S/:math:`{\mu}m`, :math:`W` = 4.33 eV [1][2]
   ============================== ============================== =========================================================== ===========

.. note::

   The conductivity is the 273 K value, the only one the handbook lists.

Examples:

>>> medium = charge_material_library['Ti']['Michaelson1977']

References:

#. \H. B. Michaelson. The work function of the elements and its periodicity, J. Appl. Phys. 48, 4729-4733 (1977) `[doi] <https://doi.org/10.1063/1.323539>`__
#. \W. M. Haynes, D. R. Lide, and T. J. Bruno (eds.). CRC Handbook of Chemistry and Physics, 97th ed., CRC Press (2016): electrical resistivity of pure metals `[doi] <https://doi.org/10.1201/9781315380476>`__

Titanium Nitride ("TiN")
========================

.. table::
   :widths: auto

   ============================= ============================== =========================================================== ===========
   Variant                       Medium                         Parameters at 300 K                                         Reference
   ============================= ============================== =========================================================== ===========
   ``'Musschoot2009'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 0.556 S/:math:`{\mu}m`, :math:`W` = 4.7 eV [1][2][3]
   ============================= ============================== =========================================================== ===========

Examples:

>>> medium = charge_material_library['TiN']['Musschoot2009']

References:

#. \J. Musschoot, Q. Xie, D. Deduytsche, S. Van den Berghe, R. L. Van Meirhaeghe, and C. Detavernier. Atomic layer deposition of titanium nitride from TDMAT precursor, Microelectron. Eng. 86, 72-77 (2009) `[doi] <https://doi.org/10.1016/j.mee.2008.09.036>`__
#. \A. Calzolari and A. Catellani. Controlling the TiN electrode work function at the atomistic level: a first principles investigation, IEEE Access 8, 156308-156313 (2020) `[doi] <https://doi.org/10.1109/ACCESS.2020.3017726>`__
#. \J. Westlinder, G. Sjoblom, and J. Olsson. Variable work function in MOS capacitors utilizing nitrogen-controlled TiN_x gate electrodes, Microelectron. Eng. 75, 389-396 (2004) `[doi] <https://doi.org/10.1016/j.mee.2004.07.061>`__

Tungsten ("W")
==============

.. table::
   :widths: auto

   ============================== ============================== =========================================================== ===========
   Variant                        Medium                         Parameters at 300 K                                         Reference
   ============================== ============================== =========================================================== ===========
   ``'Michaelson1977'`` (default) :class:`ChargeConductorMedium` :math:`\sigma` = 18.4 S/:math:`{\mu}m`, :math:`W` = 4.55 eV [1][2]
   ============================== ============================== =========================================================== ===========

Examples:

>>> medium = charge_material_library['W']['Michaelson1977']

References:

#. \H. B. Michaelson. The work function of the elements and its periodicity, J. Appl. Phys. 48, 4729-4733 (1977) `[doi] <https://doi.org/10.1063/1.323539>`__
#. \P. D. Desai, T. K. Chu, H. M. James, and C. Y. Ho. Electrical resistivity of selected elements, J. Phys. Chem. Ref. Data 13, 1069-1096 (1984) `[doi] <https://doi.org/10.1063/1.555723>`__

