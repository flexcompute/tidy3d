"""Holds the reference materials for Tidy3D material library."""

from __future__ import annotations

from pydantic import Field

from tidy3d.components.base import Tidy3dBaseModel


class ReferenceData(Tidy3dBaseModel):
    """Reference data."""

    doi: str | None = Field(default=None, title="DOI", description="DOI of the reference.")
    journal: str | None = Field(
        default=None,
        title="Journal publication info",
        description="Publication info in the order of author, title, journal volume, and year.",
    )
    url: str | None = Field(
        default=None,
        title="URL link",
        description="Some reference can be accessed through a url link to its pdf etc.",
    )
    manufacturer: str | None = Field(
        default=None,
        title="Manufacturer",
        description="Name of the manufacturer, e.g., Rogers, Arlon.",
    )
    datasheet_title: str | None = Field(
        default=None,
        title="Datasheet Title",
        description="Title of the datasheet.",
    )


material_refs = {
    "Li2014": ReferenceData(
        journal="Y. Li, A. Chernikov, X. Zhang, A. Rigosi, H. M. Hill, A. M. van der Zande, "
        "D. A. Chenet, E. Shih, J. Hone, and T. F. Heinz. Measurement of the optical dielectric "
        "function of monolayer transition-metal dichalcogenides: MoS2, MoSe2, WS2, and WSe2, "
        "Phys. Rev. B 90, 205422 (2014)",
        doi="https://doi.org/10.1103/PhysRevB.90.205422",
    ),
    "Yang2015": ReferenceData(
        journal="H. U. Yang, J. D'Archangel, M. L. Sundheimer, E. Tucker, G. D. Boreman, "
        "M. B. Raschke. Optical dielectric function of silver, Phys. Rev. B 91, 235137 (2015)",
        doi="https://journals.aps.org/prb/abstract/10.1103/PhysRevB.91.235137",
    ),
    "Olmon2012": ReferenceData(
        journal="R. L. Olmon, B. Slovick, T. W. Johnson, D. Shelton, S.-H. Oh, "
        "G. D. Boreman, and M. B. Raschke. Optical dielectric function of "
        "gold, Phys. Rev. B 86, 235147 (2012)",
        doi="https://doi.org/10.1103/PhysRevB.86.235147",
    ),
    "Rakic1995": ReferenceData(
        journal="A. D. Rakic. Algorithm for the determination of intrinsic optical "
        "constants of metal films: application to aluminum, Appl. Opt. 34, 4755-4767 (1995)",
        doi="https://doi.org/10.1364/AO.34.004755",
    ),
    "Rakic1998": ReferenceData(
        journal="A. D. Rakic, A. B. Djurisic, J. M. Elazar, and M. L. Majewski. "
        "Optical properties of metallic films for vertical-cavity optoelectronic "
        "devices, Appl. Opt. 37, 5271-5283 (1998)",
        doi="https://doi.org/10.1364/AO.37.005271",
    ),
    "JohnsonChristy1972": ReferenceData(
        journal="P. B. Johnson and R. W. Christy. Optical constants of the noble "
        "metals, Phys. Rev. B 6, 4370-4379 (1972)",
        doi="https://doi.org/10.1103/PhysRevB.6.4370",
    ),
    "Horiba": ReferenceData(
        journal="Horiba Technical Note 08: Lorentz Dispersion Model",
        url="http://www.horiba.com/fileadmin/uploads/Scientific/Downloads"
        "/OpticalSchool_CN/TN/ellipsometer/Lorentz_Dispersion_Model.pdf",
    ),
    "FernOnton1971": ReferenceData(
        journal="R. E. Fern and A. Onton. Refractive index of AlAs, "
        "J. Appl. Phys. 42, 3499-3500 (1971)",
        doi="https://doi.org/10.1063/1.1660760",
    ),
    "Sultanova2009": ReferenceData(
        journal="N. Sultanova, S. Kasarova and I. Nikolov. Dispersion properties "
        "of optical polymers, Acta Physica Polonica A 116, 585-587 (2009)",
        doi="https://doi.org/10.12693/aphyspola.116.585",
    ),
    "Malitson1965": ReferenceData(
        journal="I. H. Malitson. Interspecimen comparison of the refractive "
        "index of fused silica, J. Opt. Soc. Am. 55, 1205-1208 (1965)",
        doi="https://doi.org/10.1364/JOSA.55.001205",
    ),
    "Tan1998": ReferenceData(
        journal="C. Z. Tan. Determination of refractive index of silica glass "
        "for infrared wavelengths by IR spectroscopy, J. Non-Cryst. Solids 223, 158-163 (1998)",
        doi="https://doi.org/10.1016/S0022-3093(97)00438-9",
    ),
    "Skauli2003": ReferenceData(
        journal="T. Skauli, P. S. Kuo, K. L. Vodopyanov, T. J. Pinguet, "
        "O. Levi, L. A. Eyres, J. S. Harris, M. M. Fejer, B. Gerard, "
        "L. Becouarn, and E. Lallier. Improved dispersion relations "
        "for GaAs and applications to nonlinear optics, J. Appl. Phys., 94, 6447-6455 (2003)",
        doi="https://doi.org/10.1063/1.1621740",
    ),
    "Icenogle1976": ReferenceData(
        journal="H. W. Icenogle, Ben C. Platt, and William L. Wolfe. "
        "Refractive indexes and temperature coefficients of germanium "
        "and silicon Appl. Opt. 15 2348-2351 (1976)",
        doi="https://doi.org/10.1364/AO.15.002348",
    ),
    "Barnes1979": ReferenceData(
        journal="N. P. Barnes and M. S. Piltch. Temperature-dependent "
        "Sellmeier coefficients and nonlinear optics average power limit "
        "for germanium J. Opt. Soc. Am. 69 178-180 (1979)",
        doi="https://doi.org/10.1364/JOSA.69.000178",
    ),
    "Nunley2016": ReferenceData(
        journal="T. S. Nunley, N. S. Fernando, N. Samarasingha, J. M. Moya, "
        "C. M. Nelson, A. A. Medina, and S. Zollner. Optical constants of "
        "germanium and thermally grown germanium dioxide from 0.5 to 6.6eV "
        "via a multisample ellipsometry investigation, J. Vac. Sci. Technol. B 34, 061205 (2016)",
        doi="https://doi.org/10.1116/1.4963075",
    ),
    "Pettit1965": ReferenceData(
        journal="G. D. Pettit and W. J. Turner. Refractive index of InP, "
        "J. Appl. Phys. 36, 2081 (1965)",
        doi="https://doi.org/10.1063/1.1714410",
    ),
    "Pikhtin1978": ReferenceData(
        journal="A. N. Pikhtin and A. D. Yas'kov. Disperson of the "
        "refractive index of semiconductors with diamond and zinc-blende "
        "structures, Sov. Phys. Semicond. 12, 622-626 (1978)",
    ),
    "HandbookOptics": ReferenceData(
        journal="Handbook of Optics, 2nd edition, Vol. 2. McGraw-Hill 1994 (ISBN 9780070479746)",
    ),
    "StephensMalitson1952": ReferenceData(
        journal="R. E. Stephens and I. H. Malitson. Index of refraction of "
        "magnesium oxide, J. Res. Natl. Bur. Stand. 49 249-252 (1952)",
        doi="https://doi.org/10.6028/jres.049.025",
    ),
    "Werner2009": ReferenceData(
        journal="W. S. M. Werner, K. Glantschnig, C. Ambrosch-Draxl. "
        "Optical constants and inelastic electron-scattering data for 17 "
        "elemental metals, J. Phys Chem Ref. Data 38, 1013-1092 (2009)",
        doi="https://doi.org/10.1063/1.3243762",
    ),
    "Luke2015": ReferenceData(
        journal="K. Luke, Y. Okawachi, M. R. E. Lamont, A. L. Gaeta, M. Lipson. "
        "Broadband mid-infrared frequency comb generation in a Si3N4 microresonator, "
        "Opt. Lett. 40, 4823-4826 (2015)",
        doi="https://doi.org/10.1364/OL.40.004823",
    ),
    "Philipp1973": ReferenceData(
        journal="H. R. Philipp. Optical properties of silicon nitride, "
        "J. Electrochim. Soc. 120, 295-300 (1973)",
        doi="https://doi.org/10.1149/1.2403440",
    ),
    "Baak1982": ReferenceData(
        journal="T. Baak. Silicon oxynitride; a material for GRIN optics, "
        "Appl. Optics 21, 1069-1072 (1982)",
        doi="https://doi.org/10.1364/AO.21.001069",
    ),
    "Nigara1968": ReferenceData(
        journal="Y. Nigara. Measurement of the optical constants of yttrium oxide, "
        "Jpn. J. Appl. Phys. 7, 404-408 (1968)",
        doi="https://doi.org/10.1143/JJAP.7.404",
    ),
    "Zelmon1997": ReferenceData(
        journal="D. E. Zelmon, D. L. Small and D. Jundt. Infrared corrected Sellmeier "
        "coefficients for congruently grown lithium niobate and 5 mol.% magnesium oxide-doped "
        "lithium niobate, J. Opt. Soc. Am. B 14, 3319-3322 (1997)",
        doi="https://doi.org/10.1364/JOSAB.14.003319",
    ),
    "Zelmon1998": ReferenceData(
        journal="D. E. Zelmon, D. L. Small and R. Page. Refractive-index measurements "
        "of undoped yttrium aluminum garnet from 0.4 to 5.0 μm, Appl. Opt. 37, 4933-4935 (1998)",
        doi="https://doi.org/10.1364/AO.37.004933",
    ),
    "SalzbergVilla1957": ReferenceData(
        journal="C. D. Salzberg and J. J. Villa. Infrared Refractive Indexes of "
        "Silicon, Germanium and Modified Selenium Glass, J. Opt. Soc. Am., 47, 244-246 (1957)",
        doi="https://doi.org/10.1364/JOSA.47.000244",
    ),
    "Tatian1984": ReferenceData(
        journal="B. Tatian. Fitting refractive-index data with the Sellmeier "
        "dispersion formula, Appl. Opt. 23, 4477-4485 (1984)",
        doi="https://doi.org/10.1364/AO.23.004477",
    ),
    "Li1993_293K": ReferenceData(
        journal="H. H. Li. Refractive index of silicon and germanium and its wavelength "
        "and temperature derivatives, J. Phys. Chem. Ref. Data 9, 561-658 (1993)",
        doi="https://doi.org/10.1063/1.555624",
    ),
    "Green2008": ReferenceData(
        journal="M. A. Green. Self-consistent optical parameters of intrinsic silicon "
        "at 300K including temperature coefficients, Sol. Energ. Mat. "
        "Sol. Cells 92, 1305–1310 (2008)",
        doi="https://doi.org/10.1016/j.solmat.2008.06.009",
    ),
    "Zemax": ReferenceData(
        journal="SCHOTT Zemax catalog 2017-01-20b",
        url="https://refractiveindex.info/download/data/2017/schott_2017-01-20.pdf",
    ),
    "Hanson2008": ReferenceData(
        journal="George W. Hanson. Dyadic Green's Functions for an Anisotropic, "
        "Non-Local Model of Biased Graphene, IEEE Trans. Antennas Propag. 56, 3, 747-757 (2008)",
        doi="https://doi.org/10.1109/TAP.2008.917005",
    ),
    "Burnett2016": ReferenceData(
        journal="John H. Burnett, Simon G. Kaplan, Eric Stover, and Adam Phenis, "
        "Refractive index measurements of Ge, "
        "Proc. SPIE 9974, Infrared Sensors, Devices, and Applications VI, 99740X "
        "(20 September 2016)",
        doi="https://doi.org/10.1117/12.2237978",
    ),
    "Palik": ReferenceData(
        journal="E. D. Palik. Handbook of Optical Constants of Solids, Academic Press (1998)",
        doi="https://doi.org/10.1016/B978-0-08-055630-7.50001-8",
    ),
    "Palik_Lossy": ReferenceData(
        journal="E. D. Palik. Handbook of Optical Constants of Solids, Academic Press (1998)",
        doi="https://doi.org/10.1016/B978-0-08-055630-7.50001-8",
    ),
    "Palik_NoLoss": ReferenceData(
        journal="E. D. Palik. Handbook of Optical Constants of Solids, Academic Press (1998)",
        doi="https://doi.org/10.1016/B978-0-08-055630-7.50001-8",
    ),
    "Palik_LowLoss": ReferenceData(
        journal="E. D. Palik. Handbook of Optical Constants of Solids, Academic Press (1998)",
        doi="https://doi.org/10.1016/B978-0-08-055630-7.50001-8",
    ),
    "Masetti1983": ReferenceData(
        journal="G. Masetti, M. Severi, and S. Solmi. Modeling of carrier mobility against "
        "carrier concentration in arsenic-, phosphorus-, and boron-doped silicon, "
        "IEEE Trans. Electron Devices 30, 764-769 (1983)",
        doi="https://doi.org/10.1109/T-ED.1983.21207",
    ),
    # Charge material references
    "Couderc2014": ReferenceData(
        journal="R. Couderc, M. Amara, and M. Lemiti. Reassessment of the intrinsic carrier "
        "density temperature dependence in crystalline silicon, J. Appl. Phys. 115, 093705 (2014)",
        doi="https://doi.org/10.1063/1.4867776",
    ),
    "Altermatt2003": ReferenceData(
        journal="P. P. Altermatt, A. Schenk, F. Geelhaar, and G. Heiser. Reassessment of the "
        "intrinsic carrier density in crystalline silicon in view of band-gap narrowing, "
        "J. Appl. Phys. 93, 1598-1604 (2003)",
        doi="https://doi.org/10.1063/1.1529297",
    ),
    "Thurmond1975": ReferenceData(
        journal="C. D. Thurmond. The standard thermodynamic functions for the formation of "
        "electrons and holes in Ge, Si, GaAs, and GaP, J. Electrochem. Soc. 122, 1133-1141 (1975)",
        doi="https://doi.org/10.1149/1.2134410",
    ),
    "DunlapWatters1953": ReferenceData(
        journal="W. C. Dunlap and R. L. Watters. Direct measurement of the dielectric "
        "constants of silicon and germanium, Phys. Rev. 92, 1396-1397 (1953)",
        doi="https://doi.org/10.1103/PhysRev.92.1396",
    ),
    "Varshni1967": ReferenceData(
        journal="Y. P. Varshni. Temperature dependence of the energy gap in semiconductors, "
        "Physica 34, 149-154 (1967)",
        doi="https://doi.org/10.1016/0031-8914(67)90062-6",
    ),
    "CaugheyThomas1967": ReferenceData(
        journal="D. M. Caughey and R. E. Thomas. Carrier mobilities in silicon empirically "
        "related to doping and field, Proc. IEEE 55, 2192-2193 (1967)",
        doi="https://doi.org/10.1109/PROC.1967.6123",
    ),
    "Lombardi1988": ReferenceData(
        journal="C. Lombardi, S. Manzini, A. Saporito, and M. Vanzi. A physically based "
        "mobility model for numerical simulation of nonplanar devices, IEEE Trans. "
        "Comput.-Aided Des. 7, 1164-1171 (1988)",
        doi="https://doi.org/10.1109/43.9186",
    ),
    "Klaassen1992": ReferenceData(
        journal="D. B. M. Klaassen, J. W. Slotboom, and H. C. de Graaff. Unified apparent "
        "bandgap narrowing in n- and p-type silicon, Solid-State Electron. 35, 125-129 (1992)",
        doi="https://doi.org/10.1016/0038-1101(92)90051-D",
    ),
    "DziewiorSchmid1977": ReferenceData(
        journal="J. Dziewior and W. Schmid. Auger coefficients for highly doped and highly "
        "excited silicon, Appl. Phys. Lett. 31, 346-348 (1977)",
        doi="https://doi.org/10.1063/1.89694",
    ),
    "Nguyen2014": ReferenceData(
        journal="H. T. Nguyen, S. C. Baker-Finch, and D. Macdonald. Temperature dependence of "
        "the radiative recombination coefficient in crystalline silicon from spectral "
        "photoluminescence, Appl. Phys. Lett. 104, 112105 (2014)",
        doi="https://doi.org/10.1063/1.4869295",
    ),
    "Niewelt2022": ReferenceData(
        journal="T. Niewelt, B. Steinhauser, A. Richter, B. Veith-Wolf, A. Fell, B. Hammann, "
        "N. E. Grant, L. Black, J. Tan, A. Youssef, J. D. Murphy, J. Schmidt, M. C. Schubert, "
        "and S. W. Glunz. Reassessment of the intrinsic bulk recombination in crystalline "
        "silicon, Sol. Energy Mater. Sol. Cells 235, 111467 (2022)",
        doi="https://doi.org/10.1016/j.solmat.2021.111467",
    ),
    "BlackMacdonald2022": ReferenceData(
        journal="L. E. Black and D. H. Macdonald. On the quantification of Auger "
        "recombination in crystalline silicon, Sol. Energy Mater. Sol. Cells 234, 111428 (2022)",
        doi="https://doi.org/10.1016/j.solmat.2021.111428",
    ),
    "PalankovskiQuay2004": ReferenceData(
        journal="V. Palankovski and R. Quay. Analysis and Simulation of Heterostructure "
        "Devices, Springer (2004), Table 3.38",
        doi="https://doi.org/10.1007/978-3-7091-0560-3",
    ),
    "FossumLee1982": ReferenceData(
        journal="J. G. Fossum and D. S. Lee. A physical model for the dependence of carrier "
        "lifetime on doping density in nondegenerate silicon, Solid-State Electron. 25, 741-747 "
        "(1982)",
        doi="https://doi.org/10.1016/0038-1101(82)90203-9",
    ),
    "Lu1981": ReferenceData(
        journal="N. C.-C. Lu, L. Gerzberg, C.-Y. Lu, and J. D. Meindl. Modeling and optimization of "
        "monolithic polycrystalline silicon resistors, IEEE Trans. Electron Devices 28, 818-830 "
        "(1981)",
        doi="https://doi.org/10.1109/T-ED.1981.20437",
    ),
    "IoffeNSM": ReferenceData(
        journal="Ioffe Institute, New Semiconductor Materials (NSM) Archive: physical "
        "properties of silicon, germanium, gallium arsenide and indium phosphide",
        url="http://www.ioffe.ru/SVA/NSM/Semicond/",
    ),
    "Menendez2023": ReferenceData(
        journal="J. Menendez, C. Xu, and J. Kouvetakis. Consistent optical and electrical "
        "determination of carrier concentrations for the accurate modeling of the transport "
        "properties of n-type Ge, Mater. Sci. Semicond. Process. 164, 107596 (2023)",
        doi="https://doi.org/10.1016/j.mssp.2023.107596",
        url="https://arxiv.org/abs/2304.04815",
    ),
    "Dresselhaus1955": ReferenceData(
        journal="G. Dresselhaus, A. F. Kip, and C. Kittel. Cyclotron resonance of electrons and "
        "holes in silicon and germanium crystals, Phys. Rev. 98, 368-384 (1955)",
        doi="https://doi.org/10.1103/PhysRev.98.368",
    ),
    "Morin1954": ReferenceData(
        journal="F. J. Morin. Lattice-scattering mobility in germanium, Phys. Rev. 93, 62-63 (1954)",
        doi="https://doi.org/10.1103/PhysRev.93.62",
    ),
    "Geiger2014": ReferenceData(
        journal="R. Geiger, J. Frigerio, M. J. Suess, D. Chrastina, G. Isella, R. Spolenak, "
        "J. Faist, and H. Sigg. Excess carrier lifetimes in Ge layers on Si, Appl. Phys. Lett. "
        "104, 062106 (2014)",
        doi="https://doi.org/10.1063/1.4865237",
    ),
    "Martin2025": ReferenceData(
        journal="P. Martin, A. Cano, I. Garcia, and I. Rey-Stolle. Review of intrinsic vs. "
        "extrinsic recombination in germanium thermophotovoltaic converters, Sol. Energy "
        "Mater. Sol. Cells 291, 113741 (2025)",
        doi="https://doi.org/10.1016/j.solmat.2025.113741",
    ),
    "ConradtAengenheister1972": ReferenceData(
        journal="R. Conradt and J. Aengenheister. Minority carrier lifetime in highly doped "
        "Ge, Solid State Commun. 10, 321-323 (1972)",
        doi="https://doi.org/10.1016/0038-1098(72)90016-6",
    ),
    "Michaelson1977": ReferenceData(
        journal="H. B. Michaelson. The work function of the elements and its periodicity, "
        "J. Appl. Phys. 48, 4729-4733 (1977)",
        doi="https://doi.org/10.1063/1.323539",
    ),
    "CRCHandbook": ReferenceData(
        journal="W. M. Haynes, D. R. Lide, and T. J. Bruno (eds.). CRC Handbook of Chemistry "
        "and Physics, 97th ed., CRC Press (2016): electrical resistivity of pure metals",
        doi="https://doi.org/10.1201/9781315380476",
    ),
    "Matula1979": ReferenceData(
        journal="R. A. Matula. Electrical resistivity of copper, gold, palladium, and silver, "
        "J. Phys. Chem. Ref. Data 8, 1147-1298 (1979)",
        doi="https://doi.org/10.1063/1.555614",
    ),
    "Desai1984Al": ReferenceData(
        journal="P. D. Desai, H. M. James, and C. Y. Ho. Electrical resistivity of aluminum and "
        "manganese, J. Phys. Chem. Ref. Data 13, 1131-1172 (1984)",
        doi="https://doi.org/10.1063/1.555725",
    ),
    "Desai1984W": ReferenceData(
        journal="P. D. Desai, T. K. Chu, H. M. James, and C. Y. Ho. Electrical resistivity of "
        "selected elements, J. Phys. Chem. Ref. Data 13, 1069-1096 (1984)",
        doi="https://doi.org/10.1063/1.555723",
    ),
    "RobertsonWallace2015": ReferenceData(
        journal="J. Robertson and R. M. Wallace. High-K materials and metal gates for CMOS "
        "applications, Mater. Sci. Eng. R 88, 1-41 (2015)",
        doi="https://doi.org/10.1016/j.mser.2014.11.001",
    ),
    "Canali1975": ReferenceData(
        journal="C. Canali, G. Majni, R. Minder, and G. Ottaviani. Electron and hole drift "
        "velocity measurements in silicon and their empirical relation to electric field "
        "and temperature, IEEE Trans. Electron Devices 22, 1045-1047 (1975)",
        doi="https://doi.org/10.1109/T-ED.1975.18267",
    ),
    "Jacoboni1977": ReferenceData(
        journal="C. Jacoboni, C. Canali, G. Ottaviani, and A. Alberigi Quaranta. A review of "
        "some charge transport properties of silicon, Solid-State Electron. 20, 77-89 (1977)",
        doi="https://doi.org/10.1016/0038-1101(77)90054-5",
    ),
    "VanOverstraetenDeMan1970": ReferenceData(
        journal="R. van Overstraeten and H. de Man. Measurement of the ionization rates in "
        "diffused silicon p-n junctions, Solid-State Electron. 13, 583-608 (1970)",
        doi="https://doi.org/10.1016/0038-1101(70)90139-5",
    ),
    "RieglerWindischhofer2021": ReferenceData(
        journal="W. Riegler and P. Windischhofer. Time resolution and efficiency of SPADs and "
        "SiPMs for photons and charged particles, Nucl. Instrum. Methods Phys. Res. A 1003, "
        "165265 (2021)",
        doi="https://doi.org/10.1016/j.nima.2021.165265",
        url="https://arxiv.org/abs/2102.00091",
    ),
    "Hurkx1992": ReferenceData(
        journal="G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers. A new "
        "recombination model for device simulation including tunneling, IEEE Trans. "
        "Electron Devices 39, 331-338 (1992)",
        doi="https://doi.org/10.1109/16.121690",
    ),
    "Mikawa1980": ReferenceData(
        journal="T. Mikawa, S. Kagawa, T. Kaneda, Y. Toyama, and O. Mikami. Crystal "
        "orientation dependence of ionization rates in germanium, Appl. Phys. Lett. 37, "
        "387-389 (1980)",
        doi="https://doi.org/10.1063/1.91932",
    ),
    "Bradley2020": ReferenceData(
        journal="L. J. Bradley, A. B. Horsfall, and A. Dyson. Modeling the key material "
        "properties of germanium for device simulation in cryogenic environments, IEEE "
        "Trans. Electron Devices 67, 4099-4104 (2020)",
        doi="https://doi.org/10.1109/TED.2020.3018097",
    ),
    "Ryder1953": ReferenceData(
        journal="E. J. Ryder. Mobility of holes and electrons in high electric fields, Phys. Rev. "
        "90, 766-769 (1953)",
        doi="https://doi.org/10.1103/PhysRev.90.766",
    ),
    "Westlinder2004": ReferenceData(
        journal="J. Westlinder, G. Sjoblom, and J. Olsson. Variable work function in MOS "
        "capacitors utilizing nitrogen-controlled TiN_x gate electrodes, Microelectron. "
        "Eng. 75, 389-396 (2004)",
        doi="https://doi.org/10.1016/j.mee.2004.07.061",
    ),
    "Musschoot2009": ReferenceData(
        journal="J. Musschoot, Q. Xie, D. Deduytsche, S. Van den Berghe, R. L. Van Meirhaeghe, "
        "and C. Detavernier. Atomic layer deposition of titanium nitride from TDMAT precursor, "
        "Microelectron. Eng. 86, 72-77 (2009)",
        doi="https://doi.org/10.1016/j.mee.2008.09.036",
    ),
    "CalzolariCatellani2020": ReferenceData(
        journal="A. Calzolari and A. Catellani. Controlling the TiN electrode work "
        "function at the atomistic level: a first principles investigation, IEEE Access "
        "8, 156308-156313 (2020)",
        doi="https://doi.org/10.1109/ACCESS.2020.3017726",
    ),
    "Thurber1981": ReferenceData(
        journal="W. R. Thurber, R. L. Mattis, Y. M. Liu, and J. J. Filliben. The relationship "
        "between resistivity and dopant density for phosphorus- and boron-doped silicon, "
        "NBS Special Publication 400-64 (1981)",
        doi="https://doi.org/10.6028/NBS.SP.400-64",
        url="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-64.pdf",
    ),
    "Blakemore1982": ReferenceData(
        journal="J. S. Blakemore. Semiconducting and other major properties of gallium "
        "arsenide, J. Appl. Phys. 53, R123-R181 (1982)",
        doi="https://doi.org/10.1063/1.331665",
    ),
    "Vurgaftman2001": ReferenceData(
        journal="I. Vurgaftman, J. R. Meyer, and L. R. Ram-Mohan. Band parameters for III-V "
        "compound semiconductors and their alloys, J. Appl. Phys. 89, 5815-5875 (2001)",
        doi="https://doi.org/10.1063/1.1368156",
    ),
    "Palankovski2000": ReferenceData(
        journal="V. Palankovski. Simulation of Heterojunction Bipolar Transistors, "
        "Dissertation, Technische Universitat Wien (2000)",
        url="https://www.iue.tuwien.ac.at/phd/palankovski/",
    ),
    "Wiley1975": ReferenceData(
        journal="J. D. Wiley. Mobility of holes in III-V compounds, Semiconductors and "
        "Semimetals 10, 91-174 (1975)",
        doi="https://doi.org/10.1016/S0080-8784(08)60332-4",
    ),
    "Walker2016": ReferenceData(
        journal="A. W. Walker, S. Heckelmann, C. Karcher, O. Hohn, C. Went, M. Niemeyer, "
        "A. W. Bett, and D. Lackner. Nonradiative lifetime extraction using power-dependent "
        "relative photoluminescence of III-V semiconductor double-heterostructures, "
        "J. Appl. Phys. 119, 155702 (2016)",
        doi="https://doi.org/10.1063/1.4945772",
    ),
    "Lush1992": ReferenceData(
        journal="G. B. Lush, H. F. MacMillan, B. M. Keyes, D. H. Levi, M. R. Melloch, "
        "R. K. Ahrenkiel, and M. S. Lundstrom. A study of minority carrier lifetime versus "
        "doping concentration in n-type GaAs grown by metalorganic chemical vapor "
        "deposition, J. Appl. Phys. 72, 1436-1442 (1992)",
        doi="https://doi.org/10.1063/1.351704",
    ),
    "Niemeyer2019": ReferenceData(
        journal="M. Niemeyer, P. Kleinschmidt, A. W. Walker, L. E. Mundt, C. Timm, R. Lang, "
        "T. Hannappel, and D. Lackner. Measurement of the non-radiative minority "
        "recombination lifetime and the effective radiative recombination coefficient in "
        "GaAs, AIP Adv. 9, 045034 (2019)",
        doi="https://doi.org/10.1063/1.5051709",
    ),
    "Strauss1993": ReferenceData(
        journal="U. Strauss, W. W. Ruhle, and K. Kohler. Auger recombination in intrinsic "
        "GaAs, Appl. Phys. Lett. 62, 55-57 (1993)",
        doi="https://doi.org/10.1063/1.108817",
    ),
    "Barnes1976": ReferenceData(
        journal="J. J. Barnes, R. J. Lomax, and G. I. Haddad. Finite-element simulation of "
        "GaAs MESFET's with lateral doping profiles and submicron gates, IEEE Trans. "
        "Electron Devices 23, 1042-1048 (1976)",
        doi="https://doi.org/10.1109/T-ED.1976.18533",
    ),
    "Quay2000": ReferenceData(
        journal="R. Quay, C. Moglestue, V. Palankovski, and S. Selberherr. A temperature "
        "dependent model for the saturation velocity in semiconductor materials, Mater. "
        "Sci. Semicond. Process. 3, 149-155 (2000)",
        doi="https://doi.org/10.1016/S1369-8001(00)00015-9",
    ),
    "Dalal1971": ReferenceData(
        journal="V. L. Dalal, A. B. Dreeben, and A. Triano. Temperature dependence of hole "
        "velocity in p-GaAs, J. Appl. Phys. 42, 2864-2867 (1971)",
        doi="https://doi.org/10.1063/1.1660641",
    ),
    "Bulman1985": ReferenceData(
        journal="G. E. Bulman, V. M. Robbins, and G. E. Stillman. The determination of "
        "impact ionization coefficients in (100) gallium arsenide using avalanche noise and "
        "photocurrent multiplication measurements, IEEE Trans. Electron Devices 32, "
        "2454-2466 (1985)",
        doi="https://doi.org/10.1109/T-ED.1985.22295",
    ),
    "Plimmer2000": ReferenceData(
        journal="S. A. Plimmer, J. P. R. David, and D. S. Ong. The merits and limitations of "
        "local impact ionization theory, IEEE Trans. Electron Devices 47, 1080-1088 (2000)",
        doi="https://doi.org/10.1109/16.841244",
    ),
    "Sotoodeh2000": ReferenceData(
        journal="M. Sotoodeh, A. H. Khalid, and A. A. Rezazadeh. Empirical low-field mobility "
        "model for III-V compounds applicable in device simulation codes, J. Appl. Phys. 87, "
        "2890-2900 (2000)",
        doi="https://doi.org/10.1063/1.372274",
    ),
    "Sotoodeh2000Thesis": ReferenceData(
        journal="M. Sotoodeh. Design, characterisation, and numerical simulation of double "
        "heterojunction bipolar transistors for microwave power applications, PhD thesis, "
        "King's College London (2000)",
        url="https://discovery.ucl.ac.uk/id/eprint/10100789/",
    ),
    "Anderson1985": ReferenceData(
        journal="D. A. Anderson, N. Apsley, P. Davies, and P. L. Giles. Compensation in "
        "heavily doped n-type InP and GaAs, J. Appl. Phys. 58, 3059-3067 (1985)",
        doi="https://doi.org/10.1063/1.335831",
    ),
    "Fischer1966": ReferenceData(
        journal="T. E. Fischer. Photoelectric emission and work function of InP, Phys. Rev. "
        "142, 519-523 (1966)",
        doi="https://doi.org/10.1103/PhysRev.142.519",
    ),
    "Meiners1986": ReferenceData(
        journal="L. G. Meiners. Temperature dependence of the dielectric constant of InP, "
        "J. Appl. Phys. 59, 1611-1613 (1986)",
        doi="https://doi.org/10.1063/1.336472",
    ),
    "LiuRosenwaks1999": ReferenceData(
        journal="A. Liu and Y. Rosenwaks. Excess carriers lifetime in InP single crystals: "
        "radiative versus nonradiative recombination, J. Appl. Phys. 86, 430-437 (1999)",
        doi="https://doi.org/10.1063/1.370748",
    ),
    "Hamilton1979": ReferenceData(
        journal="D. K. Hamilton. Measurements of the velocity-field characteristic of indium "
        "phosphide, D.Phil. thesis, University of Oxford (1979)",
        url="https://ora.ox.ac.uk/objects/uuid:4822e76e-9bbc-45ee-9d20-af464e36645b",
    ),
    "Cook1982": ReferenceData(
        journal="L. W. Cook, G. E. Bulman, and G. E. Stillman. Electron and hole impact "
        "ionization coefficients in InP determined by photomultiplication measurements, "
        "Appl. Phys. Lett. 40, 589-591 (1982)",
        doi="https://doi.org/10.1063/1.93190",
    ),
    "Cheong2015": ReferenceData(
        journal="J. S. Cheong, M. M. Hayat, X. Zhou, and J. P. R. David. Relating the "
        "experimental ionization coefficients in semiconductors to the nonlocal ionization "
        "coefficients, IEEE Trans. Electron Devices 62, 1946-1952 (2015)",
        doi="https://doi.org/10.1109/TED.2015.2422789",
    ),
    "Fontanella1974": ReferenceData(
        journal="J. Fontanella, C. Andeen, and D. Schuele. Low-frequency dielectric constants "
        "of alpha-quartz, sapphire, MgF2, and MgO, J. Appl. Phys. 45, 2852-2854 (1974)",
        doi="https://doi.org/10.1063/1.1663690",
    ),
}
