"""Built-in charge media, indexed like the optical material library.

Silicon, germanium, gallium arsenide and indium phosphide have a default
``LowField`` variant and a ``HighField`` variant that adds a high-field
mobility, impact ionization and tunneling. Insulators, metals and degenerate
polysilicon have one variant, keyed by its main reference. Each variant lists
the references its values are taken from or fitted to. Values describe bulk crystal unless the documentation says otherwise.
Calibrate lifetimes, thin-film mobilities, strained band gaps and deposited
work functions against measurements of your own devices. The charge material
library page of the documentation lists what each variant contains.

Each entry is a charge medium. Wrap it in a ``MultiPhysicsMedium`` when a
structure also needs optical or heat properties. A doped copy keeps the name of
the library medium, and ``MediumMediumInterface`` finds media by name, so give
each doped region its own name.

Example
-------
>>> import tidy3d as td
>>> silicon = td.charge_material_library["cSi"].medium
>>> sorted(td.charge_material_library["cSi"].variants)
['HighField', 'LowField']
>>> p_silicon = silicon.updated_copy(
...     name="Si_p", N_a=[td.ConstantDoping(concentration=1e17)]
... )
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.material.solver_types import ChargeMediumType
from tidy3d.components.material.tcad.charge import (
    AnisotropicPermittivity,
    ChargeConductorMedium,
    ChargeInsulatorMedium,
    SemiconductorMedium,
)
from tidy3d.components.tcad.bandgap import SlotboomBandGapNarrowing, VarshniEnergyBandGap
from tidy3d.components.tcad.effective_DOS import (
    DualValleyEffectiveDOS,
    IsotropicEffectiveDOS,
    MultiValleyEffectiveDOS,
)
from tidy3d.components.tcad.generation_recombination import (
    AugerRecombination,
    HurkxDirectBandToBandTunneling,
    HurkxTrapAssistedTunneling,
    PalankovskiQuayApproxCarrierLifetime,
    RadiativeRecombination,
    SelberherrImpactIonization,
    ShockleyReedHallRecombination,
)
from tidy3d.components.tcad.mobility import (
    CanaliFieldDependence,
    CaugheyThomasMobility,
    MasettiMobility,
    TransferredElectronFieldDependence,
)
from tidy3d.components.types import TYPE_TAG_STR
from tidy3d.exceptions import SetupError

from .material_library import MaterialLibrary
from .material_reference import ReferenceData, material_refs
from .util import repr_pretty_with_rich, summarize_material_item, summarize_material_item_rich

if TYPE_CHECKING:
    from IPython.lib.pretty import RepresentationPrinter
    from rich.panel import Panel

    from tidy3d.compat import Self
    from tidy3d.components.tcad.mobility import FieldDependenceType


class ChargeVariantItem(Tidy3dBaseModel):
    """References and charge medium of one variant of a charge material."""

    reference: list[ReferenceData] | None = Field(
        default=None,
        title="Reference information",
        description="A list of references related to this variant.",
    )
    medium: ChargeMediumType = Field(
        discriminator=TYPE_TAG_STR,
        title="Charge model",
        description="Charge medium used by charge and conduction simulations.",
    )


class ChargeMaterialItem(Tidy3dBaseModel):
    """A charge material that includes one or more variants."""

    name: str = Field(title="Name", description="Name of the material.")
    variants: dict[str, ChargeVariantItem] = Field(
        title="Dictionary of available variants for this material",
        description="A dictionary of available variants for this material "
        "that maps from a key to the variant model.",
    )
    default: str = Field(title="Default variant", description="Key of the default variant.")

    @model_validator(mode="after")
    def _default_in_variants(self) -> Self:
        """The default variant must be one of ``variants``."""
        if self.default not in self.variants:
            raise SetupError(
                f"The default variant '{self.default}' is not one of the variants "
                f"{sorted(self.variants)}."
            )
        return self

    def __getitem__(self, variant_name: str) -> ChargeMediumType:
        """The charge medium of the named variant."""
        return self.variants[variant_name].medium

    @property
    def medium(self) -> ChargeMediumType:
        """The charge medium of the default variant."""
        return self.variants[self.default].medium

    def __str__(self) -> str:
        return summarize_material_item(self)

    def __rich__(self) -> Panel:
        return summarize_material_item_rich(self)

    def _repr_pretty_(self, p: RepresentationPrinter, cycle: bool) -> None:
        return repr_pretty_with_rich(self, p, cycle)


def _with_high_field_models(
    low_field: SemiconductorMedium,
    name: str,
    field_dependence_n: FieldDependenceType,
    field_dependence_p: FieldDependenceType,
    trap_assisted_tunneling: HurkxTrapAssistedTunneling,
    impact_ionization: SelberherrImpactIonization,
    band_to_band_tunneling: HurkxDirectBandToBandTunneling | None = None,
) -> SemiconductorMedium:
    """The low-field medium with the high-field models added on top of it.

    Deriving one variant from the other shares the band parameters, low-field
    mobility coefficients and recombination rates by construction, so the pair
    can only differ by the added models and the name, which keeps the two
    distinguishable in one simulation.
    """
    generation_recombination = [
        model.updated_copy(field_enhancement=trap_assisted_tunneling)
        if isinstance(model, ShockleyReedHallRecombination)
        else model
        for model in low_field.R
    ]
    generation_recombination.append(impact_ionization)
    if band_to_band_tunneling is not None:
        generation_recombination.append(band_to_band_tunneling)
    return low_field.updated_copy(
        name=name,
        mobility_n=low_field.mobility_n.updated_copy(field_dependence=field_dependence_n),
        mobility_p=low_field.mobility_p.updated_copy(field_dependence=field_dependence_p),
        R=generation_recombination,
    )


# Couderc 2014 density-of-states masses at 300 K, m_dc = 1.09 and m_dv = 1.00
# (their Eqs. 18 and 19, with B_v negative as their Fig. 5 requires), which
# reproduce the intrinsic density of 9.65e9 cm^-3 that Altermatt 2003
# recommends. They give N_c = 2.86e19 and N_v = 2.51e19
# cm^-3 at 300 K. Couderc's masses vary with temperature, so these constants
# keep n_i within 5% of their n_i(T) from 250 to 350 K and within 7% at 400 K.
_SI_N_C = IsotropicEffectiveDOS(m_eff=1.09)
_SI_N_V = IsotropicEffectiveDOS(m_eff=1.00)

# Thurmond 1975 fit of the measured silicon gap to the Varshni form, as Couderc
# 2014 reprints it (Table I). E_g(300 K) = 1.1245 eV, which with the densities
# of states above gives n_i = 9.60e9 cm^-3, within 1% of Altermatt's 9.65e9.
_SI_E_G = VarshniEnergyBandGap(eg_0=1.17, alpha=4.73e-4, beta=636.0)

_SI_ELECTRON_AFFINITY = 4.05  # eV, Ioffe NSM
_SI_PERMITTIVITY = 11.7  # Dunlap and Watters 1953, measured at 1 MHz

# Palankovski and Quay 2004 silicon lifetimes (Table 3.38, which cites Fossum
# and Lee 1982): tau_max (N/N_ref)^-gamma (their Eqs. 3.157 and 3.158) with the
# (300/T)^1.5 of Eqs. 3.160 and 3.161. Below N_ref the lifetime holds at
# tau_max, the lightly doped limit.
_SI_SRH_DOPING_DEPENDENT = ShockleyReedHallRecombination(
    tau_n=PalankovskiQuayApproxCarrierLifetime(tau_max=1e-5, N_ref=1e16, gamma=1.0, alpha_T=-1.5),
    tau_p=PalankovskiQuayApproxCarrierLifetime(tau_max=3e-6, N_ref=1e16, gamma=1.0, alpha_T=-1.5),
)

# Low carrier density limit of Nguyen 2014, from spectral photoluminescence,
# which Niewelt 2022 recommends (Table 2). Screening by free carriers lowers
# the coefficient at high carrier densities, which a constant does not follow.
_SI_RADIATIVE = RadiativeRecombination(r_const=4.76e-15)

# Niewelt 2022 (Table 2), after the Black and Macdonald 2022 reanalysis of the
# Dziewior and Schmid 1977 measurements. These omit Coulomb enhancement, so
# below about 3e18 cm^-3 they underestimate the rate, about 1.5 times at 1e18.
_SI_AUGER = AugerRecombination(c_n=3.41e-31, c_p=1.17e-31)

# Klaassen 1992. min_N is a cut-off below which the narrowing, 0.35 meV at
# 1e15 cm^-3, is dropped.
_SI_BGN = SlotboomBandGapNarrowing(v1=6.92e-3, n2=1.3e17, c2=0.5, min_N=1e15)

cSi_charge_low_field = SemiconductorMedium(
    name="cSi_LowField",
    permittivity=_SI_PERMITTIVITY,
    N_c=_SI_N_C,
    N_v=_SI_N_V,
    E_g=_SI_E_G,
    electron_affinity=_SI_ELECTRON_AFFINITY,
    # Masetti 1983 doping dependence as Lombardi 1988 tabulates it (Tables I and
    # II), with Lombardi's temperature law, which scales the plateau only,
    # (T/300)^-2.5 for electrons and ^-2.2 for holes. exp_0 stays zero: a
    # non-zero value would drive the high-doping asymptote
    # mu_0 * (T/300)**exp_0 - mu_1 through zero within a few hundred kelvin.
    # The boron set suppresses the mu_0 floor below Pc. mu_min2 = 0 follows
    # Thurber's boron fit (NBS SP 400-64, Eq. 5), which subtracts no floor from
    # the plateau.
    mobility_n=MasettiMobility(
        mu_max=1417.0,
        mu_0=52.2,
        mu_1=43.4,
        Cr=9.68e16,
        Cs=3.43e20,
        alpha=0.68,
        beta=2.0,
        exp_max=-2.5,
        exp_0=0.0,
    ),
    mobility_p=MasettiMobility(
        mu_max=470.5,
        mu_0=44.9,
        mu_min2=0.0,
        mu_1=29.0,
        Pc=9.23e16,
        Cr=2.23e17,
        Cs=6.10e20,
        alpha=0.719,
        beta=2.0,
        exp_max=-2.2,
        exp_0=0.0,
    ),
    R=[_SI_SRH_DOPING_DEPENDENT, _SI_RADIATIVE, _SI_AUGER],
    delta_E_g=_SI_BGN,
)

cSi_charge_high_field = _with_high_field_models(
    cSi_charge_low_field,
    "cSi_HighField",
    # Canali 1975 as Jacoboni 1977 quotes it (Table 5), for high-purity silicon
    # with the field along <111>: v_sat = 1.53e9 T^-0.87 and 1.62e8 T^-0.52 cm/s,
    # beta = 2.57e-2 T^0.66 and 0.46 T^0.17, evaluated at 300 K.
    field_dependence_n=CanaliFieldDependence(
        v_sat=1.07e7, beta=1.109, exp_v_sat=-0.87, exp_beta=0.66
    ),
    field_dependence_p=CanaliFieldDependence(
        v_sat=8.34e6, beta=1.213, exp_v_sat=-0.52, exp_beta=0.17
    ),
    # Hurkx 1992 fitted one tunneling mass, 0.25 m0, to measured silicon diode
    # characteristics with this model and uses it for both carriers.
    trap_assisted_tunneling=HurkxTrapAssistedTunneling(m_t_n=0.25, m_t_p=0.25),
    # van Overstraeten and de Man 1970, Chynoweth form. The electron pair holds
    # from 1.75e5 to 6.0e5 V/cm. The hole pair is their lower-field branch,
    # 1.75e5 to 4.0e5 V/cm, and above 4e5 V/cm it exceeds their upper branch,
    # by 19% at 5e5 and 33% at 6e5 V/cm. Ranges and branches as Riegler and
    # Windischhofer 2021 print them (Eqs. 92 to 94).
    impact_ionization=SelberherrImpactIonization(
        alpha_n_inf=7.03e5,
        alpha_p_inf=1.582e6,
        E_n_crit=1.231e6,
        E_p_crit=2.036e6,
        beta_n=1.0,
        beta_p=1.0,
        formulation="GradQuasiFermi",
    ),
    # Hurkx 1992 silicon parameters. The exponent 2.5 is the indirect-gap
    # value; tunneling only becomes appreciable above roughly 7e5 V/cm.
    band_to_band_tunneling=HurkxDirectBandToBandTunneling(A=4e14, B=1.9e7, E_0=1.0, sigma=2.5),
)

# Germanium's conduction band has four equivalent L valleys with m_l = 1.58
# and m_t = 0.082, the cyclotron resonance masses of Dresselhaus, Kip and
# Kittel 1955, giving N_c = 1.03e19 cm^-3 at 300 K. The valence band is the
# light/heavy hole pair, m_lh = 0.043 and m_hh = 0.33 (Ioffe NSM), giving
# N_v = 4.98e18 cm^-3. With the band gap below these give n_i = 1.9e13 cm^-3
# at 300 K.
_GE_N_C = MultiValleyEffectiveDOS(m_eff_long=1.58, m_eff_trans=0.082, N_valley=4)
_GE_N_V = DualValleyEffectiveDOS(m_eff_lh=0.043, m_eff_hh=0.33)
# Varshni coefficients of Thurmond 1975. E_g(300 K) = 0.6634 eV.
_GE_E_G = VarshniEnergyBandGap(eg_0=0.7437, alpha=4.774e-4, beta=235.0)

Ge_charge_low_field = SemiconductorMedium(
    name="Ge_LowField",
    permittivity=16.2,  # Ioffe NSM
    N_c=_GE_N_C,
    N_v=_GE_N_V,
    E_g=_GE_E_G,
    electron_affinity=4.0,  # eV, Ioffe NSM
    # Menendez 2023 fitted electron mobilities corrected for the Hall factor,
    # and hole mobilities without a Hall-factor correction. Their electron fit changes exponent
    # at 1e17 cm^-3 by donor; this is a Caughey-Thomas fit to its phosphorus
    # curve, within 10% from 1e14 to 1e20 cm^-3 (arsenic runs 15% lower at
    # 1e19). Their hole fit is of the Caughey-Thomas form without a floor; the
    # floor of 1 cm^2/(V s) moves it by under 1% up to 1e20 cm^-3. Their
    # electron law scales the whole curve as T^-1.66. The holes take the
    # T^-2.33 that Morin 1954 measured for lattice scattering.
    mobility_n=CaugheyThomasMobility(
        mu_min=139.0,
        mu=3786.0,
        ref_N=1.41e17,
        exp_N=0.567,
        exp_1=-1.66,
        exp_2=-1.66,
        exp_3=0.0,
        exp_4=0.0,
    ),
    mobility_p=CaugheyThomasMobility(
        mu_min=1.0,
        mu=1776.0,
        ref_N=1.393e17,
        exp_N=0.434,
        exp_1=-2.33,
        exp_2=-2.33,
        exp_3=0.0,
        exp_4=0.0,
    ),
    R=[
        # Epitaxial germanium on silicon, not bulk: Geiger 2014 measured 0.4 to
        # 2.6 ns in such films, limited by the defective interface the 4.2%
        # lattice mismatch leaves. Raise these to the 1e-3 s of a bulk crystal
        # when modelling one.
        ShockleyReedHallRecombination(tau_n=1e-9, tau_p=1e-9),
        # Upper end of the 5.2 to 6.4e-14 cm^3/s in current use (Martin 2025).
        RadiativeRecombination(r_const=6.4e-14),
        # Conradt and Aengenheister 1972, measured in highly doped germanium,
        # as Martin 2025 tabulates it (Table 1).
        AugerRecombination(c_n=1e-31, c_p=1e-31),
    ],
    delta_E_g=None,
)

Ge_charge_high_field = _with_high_field_models(
    Ge_charge_low_field,
    "Ge_HighField",
    # Bradley 2020, <100> germanium. Their saturation velocity falls linearly
    # with temperature, v_sat = A - B (T/300): ``v_sat`` is its 300 K value
    # (1.60e7 - 1.03e7 and 1.24e7 - 6.48e6) and ``exp_v_sat`` its tangent
    # there, within 9% of the linear law from 250 to 350 K. The electron
    # exponent is their <100> row above 130 K. Both of their hole exponent
    # rows are labelled <111>, so the hole exponent is fitted to the 300 K
    # hole drift velocities Ryder 1953 measured, as Bradley plots them, which
    # it follows to within 5% up to 8.7 kV/cm, and held temperature
    # independent.
    field_dependence_n=CanaliFieldDependence(v_sat=5.7e6, beta=2.0, exp_v_sat=-1.81, exp_beta=0.10),
    field_dependence_p=CanaliFieldDependence(v_sat=5.92e6, beta=1.5, exp_v_sat=-1.1),
    # Ioffe NSM germanium: L-valley conductivity effective mass and light hole
    # mass.
    trap_assisted_tunneling=HurkxTrapAssistedTunneling(m_t_n=0.12, m_t_p=0.043),
    # Mikawa 1980 Chynoweth fit for <100> germanium. Holes ionize faster than
    # electrons below 5.7e5 V/cm, the opposite of silicon.
    impact_ionization=SelberherrImpactIonization(
        alpha_n_inf=8.04e6,
        alpha_p_inf=6.39e6,
        E_n_crit=1.4e6,
        E_p_crit=1.27e6,
        beta_n=1.0,
        beta_p=1.0,
        formulation="GradQuasiFermi",
    ),
    # No band-to-band tunneling. Add one with ``updated_copy`` if a tunneling
    # current has been fitted for the film in question.
)

# Gallium arsenide band gap and Gamma-valley electron mass from Vurgaftman
# 2001. Their L and X valleys lie 0.28 and 0.48 eV above the Gamma valley at
# 300 K and add less than 0.1% to N_c. The hole masses are the heavy and light
# hole Ioffe NSM tabulates.
GaAs_charge_low_field = SemiconductorMedium(
    name="GaAs_LowField",
    permittivity=12.9,  # Ioffe NSM
    N_c=IsotropicEffectiveDOS(m_eff=0.067),
    N_v=DualValleyEffectiveDOS(m_eff_lh=0.082, m_eff_hh=0.51),
    E_g=VarshniEnergyBandGap(eg_0=1.519, alpha=5.405e-4, beta=204.0),
    electron_affinity=4.07,  # eV, Ioffe NSM
    # Palankovski 2000 electrons and Sotoodeh 2000 holes. Palankovski's hole
    # plateau of 800 cm^2/(V s) is twice the measured 400.
    mobility_n=CaugheyThomasMobility(
        mu_min=800.0,
        mu=8500.0,
        ref_N=1e17,
        exp_N=0.5,
        exp_1=-0.9,
        exp_2=-2.2,
        exp_3=6.2,
        exp_4=0.0,
    ),
    mobility_p=CaugheyThomasMobility(
        mu_min=20.0,
        mu=491.5,
        ref_N=1.48e17,
        exp_N=0.38,
        exp_1=0.0,
        exp_2=-2.2,
        exp_3=3.0,
        exp_4=0.0,
    ),
    R=[
        # Walker 2016 measured 5.7 ns for electrons in p-type epitaxial layers
        # doped 2 to 3e17 cm^-3. The hole lifetime is Ioffe NSM's longest.
        # n-type layers below 1e18 cm^-3 show no evidence of Shockley-Read-Hall
        # recombination (Lush 1992): radiative recombination sets their hole
        # lifetime.
        ShockleyReedHallRecombination(tau_n=5.7e-9, tau_p=3e-6),
        # Internal coefficient with photon recycling taken out (Niemeyer
        # 2019). A thick absorber reabsorbs a fraction f of the emitted photons:
        # scale ``r_const`` by (1 - f) to model it without photon transport.
        RadiativeRecombination(r_const=3.3e-10),
        # Strauss 1993 measured an effective Auger coefficient of 7e-30 cm^6/s
        # in intrinsic GaAs, taken here as c_n + c_p and split evenly: a
        # measurement at n = p cannot separate the two.
        AugerRecombination(c_n=3.5e-30, c_p=3.5e-30),
    ],
    # No published narrowing fit of the Slotboom form.
    delta_E_g=None,
)

GaAs_charge_high_field = _with_high_field_models(
    GaAs_charge_low_field,
    "GaAs_HighField",
    # Transferred-electron form of Barnes 1976 with Palankovski's F_0 and
    # gamma. Quay 2000 gives v_sat300 / (1 - A + A T/300); its tangent at
    # 300 K, exp_v_sat = -A, stays within 2% of it over their 200 to 400 K. At
    # 1e15 cm^-3 the drift velocity peaks at 2.0e7 cm/s near 3.4 kV/cm. The
    # measured curves Blakemore 1982 compiles peak at 1.9 to 2.1e7 cm/s between
    # 3.6 and 3.9 kV/cm.
    field_dependence_n=TransferredElectronFieldDependence(
        v_sat=7.2e6, F_0=4.0e3, gamma=4.0, exp_v_sat=-0.44
    ),
    # Quay 2000 hole saturation velocity. beta = 2 fits the drift velocity
    # Dalal 1971 measured to within 16%; Palankovski's III-V default of 1 is
    # up to 35% low above 10 kV/cm.
    field_dependence_p=CanaliFieldDependence(v_sat=9.0e6, beta=2.0, exp_v_sat=-0.59),
    # Vurgaftman 2001 Gamma-valley mass and light hole mass along [001].
    trap_assisted_tunneling=HurkxTrapAssistedTunneling(m_t_n=0.067, m_t_p=0.090),
    # Bulman 1985 as Plimmer 2000 parameterizes it, (100) GaAs, measured
    # between 2.2e5 and 6.25e5 V/cm.
    impact_ionization=SelberherrImpactIonization(
        alpha_n_inf=1.89e5,
        alpha_p_inf=2.21e5,
        E_n_crit=5.75e5,
        E_p_crit=6.57e5,
        beta_n=1.82,
        beta_p=1.75,
        formulation="GradQuasiFermi",
    ),
    # No band-to-band tunneling: no GaAs parameter set is traceable to a
    # measurement.
)

# Indium phosphide band gap and Gamma-valley electron mass from Vurgaftman
# 2001, who recommend this gap law from 0 K to somewhat above room
# temperature. Static permittivity measured by Meiners 1986. Hole masses and
# recombination from Ioffe NSM.
InP_charge_low_field = SemiconductorMedium(
    name="InP_LowField",
    permittivity=12.56,
    N_c=IsotropicEffectiveDOS(m_eff=0.0795),
    N_v=DualValleyEffectiveDOS(m_eff_lh=0.089, m_eff_hh=0.6),
    E_g=VarshniEnergyBandGap(eg_0=1.4236, alpha=3.63e-4, beta=162.0),
    electron_affinity=4.38,  # eV, Ioffe NSM; Fischer 1966 photoemission gives 4.40
    # Sotoodeh 2000 electrons as Sotoodeh's thesis prints them (Table 5.9), with
    # their temperature laws: mu falls as (T/300)^-2 and ref_N rises as
    # (T/300)^3.25, while mu_min and exp_N do not change. They follow the mean
    # Hall mobility Anderson 1985 measured to within 15% up to 1e19 cm^-3. The
    # holes are a fit to Wiley's 1975 line
    # as Ioffe NSM plots it, with the (T/300)^-2.2 Ioffe NSM gives for lightly
    # doped material on mu only.
    mobility_n=CaugheyThomasMobility(
        mu_min=400.0,
        mu=5200.0,
        ref_N=3e17,
        exp_N=0.47,
        exp_1=0.0,
        exp_2=-2.0,
        exp_3=3.25,
        exp_4=0.0,
    ),
    mobility_p=CaugheyThomasMobility(
        mu_min=8.2,
        mu=161.8,
        ref_N=7.82e17,
        exp_N=0.821,
        exp_1=0.0,
        exp_2=-2.2,
        exp_3=0.0,
        exp_4=0.0,
    ),
    R=[
        # Ioffe NSM's longest lifetimes, those of pure material. Doped n-type
        # crystals recombine through traps much faster than 3 us (Liu 1999):
        # lower ``tau_p`` for them.
        ShockleyReedHallRecombination(tau_n=2e-9, tau_p=3e-6),
        RadiativeRecombination(r_const=1.2e-10),
        AugerRecombination(c_n=9e-31, c_p=9e-31),
    ],
    delta_E_g=None,
)

InP_charge_high_field = _with_high_field_models(
    InP_charge_low_field,
    "InP_HighField",
    # Palankovski's F_0 and gamma with the Quay 2000 saturation velocity and
    # its tangent exponent. At 1e15 cm^-3 the drift velocity peaks at 2.8e7
    # cm/s near 8.7 kV/cm; Hamilton 1979 measured 2.4e7 cm/s at 10.7 kV/cm.
    field_dependence_n=TransferredElectronFieldDependence(
        v_sat=6.8e6, F_0=1.0e4, gamma=3.0, exp_v_sat=-0.31
    ),
    # Quay 2000 takes the hole saturation velocity, 7e6 cm/s, from Monte
    # Carlo, with Palankovski's III-V default beta = 1.
    field_dependence_p=CanaliFieldDependence(v_sat=7.0e6, beta=1.0),
    # Vurgaftman 2001 Gamma-valley mass and light hole mass along [001].
    trap_assisted_tunneling=HurkxTrapAssistedTunneling(m_t_n=0.0795, m_t_p=0.121),
    # Cook 1982, the branch fitted between 3.8e5 and 5.6e5 V/cm, where InP
    # breaks down. Outside it, Cook's lower-field branch and the higher-field
    # branch Cheong 2015 tabulates are lower, by up to 1.5 times between 3e5
    # and 7e5 V/cm and by about 2 at 2.4e5 V/cm and above 1e6 V/cm. Holes
    # ionize faster than electrons.
    impact_ionization=SelberherrImpactIonization(
        alpha_n_inf=2.93e6,
        alpha_p_inf=1.62e6,
        E_n_crit=2.64e6,
        E_p_crit=2.11e6,
        beta_n=1.0,
        beta_p=1.0,
        formulation="GradQuasiFermi",
    ),
)

# Static dielectric constants from the Robertson and Wallace 2015 high-k review.
# Alumina takes the value they give for atomic layer deposited films, the
# deposition method they name as preferred. Use ``Sapphire`` for the crystal.
SiO2_charge = ChargeInsulatorMedium(name="SiO2", permittivity=3.9)
Si3N4_charge = ChargeInsulatorMedium(name="Si3N4", permittivity=7.0)
Al2O3_charge = ChargeInsulatorMedium(name="Al2O3", permittivity=8.0)
HfO2_charge = ChargeInsulatorMedium(name="HfO2", permittivity=25.0)

# Single-crystal sapphire is uniaxial. Fontanella 1974 measured 9.395
# perpendicular and 11.589 parallel to the c axis at 1 kHz and 300 K, the
# low-frequency values the paper reports. The c axis is the local z axis:
# rotate the tensor for a substrate cut other than c-plane.
Sapphire_charge = ChargeInsulatorMedium(
    name="Sapphire",
    permittivity=AnisotropicPermittivity(xx=9.395, yy=9.395, zz=11.589),
)

# Conductivities invert the recommended resistivities of annealed, high purity
# bulk metal at 300 K, from Desai 1984 for aluminum and tungsten and Matula
# 1979 for copper and gold, into the S/um the solver expects. The CRC Handbook
# lists titanium at 273 K only, 39e-8 Ohm m. Work functions are Michaelson 1977
# polycrystalline values. A real film shifts with its purity and the crystal
# facets on its surface, so override ``work_function`` when a measured barrier
# or flat-band voltage is available.
Al_charge = ChargeConductorMedium(name="Al", conductivity=36.6, work_function=4.28)
Cu_charge = ChargeConductorMedium(name="Cu", conductivity=58.0, work_function=4.65)
W_charge = ChargeConductorMedium(name="W", conductivity=18.4, work_function=4.55)
Au_charge = ChargeConductorMedium(name="Au", conductivity=44.0, work_function=5.10)
Ti_charge = ChargeConductorMedium(name="Ti", conductivity=2.56, work_function=4.33)

# Titanium nitride is a deposited compound, so neither the bulk resistivity
# tables nor the Michaelson table applies. The conductivity is the
# 180 uOhm-cm Musschoot 2009 reached with plasma enhanced atomic layer
# deposition. 4.7 eV is the value Calzolari 2020 says is generally assumed for
# TiN. Both depend strongly on the process: the work function Westlinder 2004
# measured on reactively sputtered films spans 4.2 to 4.9 eV across nitrogen
# flow alone, so override ``work_function`` against a measured flat-band voltage.
TiN_charge = ChargeConductorMedium(name="TiN", conductivity=0.556, work_function=4.7)

# Degenerately doped polysilicon pins its Fermi level at a band edge, so the
# work function is the silicon electron affinity for n+ and that affinity plus
# the band gap for p+. Conductivities invert the resistivities Lu 1981 measured
# near 5e19 cm^-3 (Fig. 6), about 3.5 mOhm cm with phosphorus and 5 with boron:
# set ``conductivity`` from a measured sheet resistance when it matters. These
# are electrodes and carry no transport of their own: model a polysilicon layer
# that has to deplete or invert as ``cSi`` with its doping.
PolySi_n_charge = ChargeConductorMedium(
    name="PolySi_n",
    conductivity=0.029,
    work_function=_SI_ELECTRON_AFFINITY,
)
PolySi_p_charge = ChargeConductorMedium(
    name="PolySi_p",
    conductivity=0.020,
    work_function=_SI_ELECTRON_AFFINITY + _SI_E_G.band_gap_energy(300.0),
)

_SI_LOW_FIELD_REFERENCES = [
    material_refs["Couderc2014"],
    material_refs["Altermatt2003"],
    material_refs["Thurmond1975"],
    material_refs["Varshni1967"],
    material_refs["DunlapWatters1953"],
    material_refs["Masetti1983"],
    material_refs["Thurber1981"],
    material_refs["Lombardi1988"],
    material_refs["Klaassen1992"],
    material_refs["Nguyen2014"],
    material_refs["Niewelt2022"],
    material_refs["BlackMacdonald2022"],
    material_refs["DziewiorSchmid1977"],
    material_refs["PalankovskiQuay2004"],
    material_refs["FossumLee1982"],
    material_refs["IoffeNSM"],
]
_SI_HIGH_FIELD_REFERENCES = [
    *_SI_LOW_FIELD_REFERENCES,
    material_refs["Canali1975"],
    material_refs["Jacoboni1977"],
    material_refs["VanOverstraetenDeMan1970"],
    material_refs["RieglerWindischhofer2021"],
    material_refs["Hurkx1992"],
]
_GE_LOW_FIELD_REFERENCES = [
    material_refs["Dresselhaus1955"],
    material_refs["Thurmond1975"],
    material_refs["Varshni1967"],
    material_refs["CaugheyThomas1967"],
    material_refs["Menendez2023"],
    material_refs["Morin1954"],
    material_refs["Geiger2014"],
    material_refs["Martin2025"],
    material_refs["ConradtAengenheister1972"],
    material_refs["IoffeNSM"],
]
_GE_HIGH_FIELD_REFERENCES = [
    *_GE_LOW_FIELD_REFERENCES,
    material_refs["Canali1975"],
    material_refs["Bradley2020"],
    material_refs["Ryder1953"],
    material_refs["Mikawa1980"],
    material_refs["Hurkx1992"],
]
_GAAS_LOW_FIELD_REFERENCES = [
    material_refs["Vurgaftman2001"],
    material_refs["Varshni1967"],
    material_refs["CaugheyThomas1967"],
    material_refs["Palankovski2000"],
    material_refs["Sotoodeh2000"],
    material_refs["Walker2016"],
    material_refs["Lush1992"],
    material_refs["Niemeyer2019"],
    material_refs["Strauss1993"],
    material_refs["IoffeNSM"],
]
_GAAS_HIGH_FIELD_REFERENCES = [
    *_GAAS_LOW_FIELD_REFERENCES,
    material_refs["Barnes1976"],
    material_refs["Quay2000"],
    material_refs["Blakemore1982"],
    material_refs["Canali1975"],
    material_refs["Dalal1971"],
    material_refs["Bulman1985"],
    material_refs["Plimmer2000"],
    material_refs["Hurkx1992"],
]
_INP_LOW_FIELD_REFERENCES = [
    material_refs["Vurgaftman2001"],
    material_refs["Meiners1986"],
    material_refs["IoffeNSM"],
    material_refs["Varshni1967"],
    material_refs["Fischer1966"],
    material_refs["CaugheyThomas1967"],
    material_refs["Sotoodeh2000"],
    material_refs["Sotoodeh2000Thesis"],
    material_refs["Anderson1985"],
    material_refs["Wiley1975"],
    material_refs["LiuRosenwaks1999"],
]
_INP_HIGH_FIELD_REFERENCES = [
    *_INP_LOW_FIELD_REFERENCES,
    material_refs["Barnes1976"],
    material_refs["Palankovski2000"],
    material_refs["Quay2000"],
    material_refs["Hamilton1979"],
    material_refs["Canali1975"],
    material_refs["Cook1982"],
    material_refs["Cheong2015"],
    material_refs["Hurkx1992"],
]
_DIELECTRIC_REFERENCES = [material_refs["RobertsonWallace2015"]]
_AL_REFERENCES = [material_refs["Michaelson1977"], material_refs["Desai1984Al"]]
_CU_AU_REFERENCES = [material_refs["Michaelson1977"], material_refs["Matula1979"]]
_W_REFERENCES = [material_refs["Michaelson1977"], material_refs["Desai1984W"]]
_TI_REFERENCES = [material_refs["Michaelson1977"], material_refs["CRCHandbook"]]
_TIN_REFERENCES = [
    material_refs["Musschoot2009"],
    material_refs["CalzolariCatellani2020"],
    material_refs["Westlinder2004"],
]
_POLYSI_REFERENCES = [
    material_refs["IoffeNSM"],
    material_refs["Thurmond1975"],
    material_refs["Lu1981"],
]


def _single_variant_item(
    name: str, key: str, medium: ChargeMediumType, reference: list[ReferenceData]
) -> ChargeMaterialItem:
    """A charge material with one variant, keyed by its primary reference."""
    return ChargeMaterialItem(
        name=name,
        variants={key: ChargeVariantItem(medium=medium, reference=reference)},
        default=key,
    )


def _semiconductor_item(
    name: str,
    low_field: SemiconductorMedium,
    low_field_reference: list[ReferenceData],
    high_field: SemiconductorMedium,
    high_field_reference: list[ReferenceData],
) -> ChargeMaterialItem:
    """A semiconductor with a low-field default and a high-field variant."""
    return ChargeMaterialItem(
        name=name,
        variants={
            "LowField": ChargeVariantItem(medium=low_field, reference=low_field_reference),
            "HighField": ChargeVariantItem(medium=high_field, reference=high_field_reference),
        },
        default="LowField",
    )


charge_material_library = MaterialLibrary(
    cSi=_semiconductor_item(
        "Silicon (Crystalline)",
        cSi_charge_low_field,
        _SI_LOW_FIELD_REFERENCES,
        cSi_charge_high_field,
        _SI_HIGH_FIELD_REFERENCES,
    ),
    Ge=_semiconductor_item(
        "Germanium",
        Ge_charge_low_field,
        _GE_LOW_FIELD_REFERENCES,
        Ge_charge_high_field,
        _GE_HIGH_FIELD_REFERENCES,
    ),
    GaAs=_semiconductor_item(
        "Gallium Arsenide",
        GaAs_charge_low_field,
        _GAAS_LOW_FIELD_REFERENCES,
        GaAs_charge_high_field,
        _GAAS_HIGH_FIELD_REFERENCES,
    ),
    InP=_semiconductor_item(
        "Indium Phosphide",
        InP_charge_low_field,
        _INP_LOW_FIELD_REFERENCES,
        InP_charge_high_field,
        _INP_HIGH_FIELD_REFERENCES,
    ),
    SiO2=_single_variant_item(
        "Silicon Dioxide", "RobertsonWallace2015", SiO2_charge, _DIELECTRIC_REFERENCES
    ),
    Si3N4=_single_variant_item(
        "Silicon Nitride", "RobertsonWallace2015", Si3N4_charge, _DIELECTRIC_REFERENCES
    ),
    Al2O3=_single_variant_item(
        "Alumina", "RobertsonWallace2015", Al2O3_charge, _DIELECTRIC_REFERENCES
    ),
    HfO2=_single_variant_item(
        "Hafnium Oxide", "RobertsonWallace2015", HfO2_charge, _DIELECTRIC_REFERENCES
    ),
    Sapphire=_single_variant_item(
        "Sapphire", "Fontanella1974", Sapphire_charge, [material_refs["Fontanella1974"]]
    ),
    Al=_single_variant_item("Aluminum", "Michaelson1977", Al_charge, _AL_REFERENCES),
    Cu=_single_variant_item("Copper", "Michaelson1977", Cu_charge, _CU_AU_REFERENCES),
    W=_single_variant_item("Tungsten", "Michaelson1977", W_charge, _W_REFERENCES),
    Au=_single_variant_item("Gold", "Michaelson1977", Au_charge, _CU_AU_REFERENCES),
    Ti=_single_variant_item("Titanium", "Michaelson1977", Ti_charge, _TI_REFERENCES),
    TiN=_single_variant_item("Titanium Nitride", "Musschoot2009", TiN_charge, _TIN_REFERENCES),
    PolySi_n=_single_variant_item(
        "Polysilicon (n+)", "Lu1981", PolySi_n_charge, _POLYSI_REFERENCES
    ),
    PolySi_p=_single_variant_item(
        "Polysilicon (p+)", "Lu1981", PolySi_p_charge, _POLYSI_REFERENCES
    ),
)
