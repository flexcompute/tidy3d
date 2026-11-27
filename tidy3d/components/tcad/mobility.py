from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.types import TYPE_TAG_STR
from tidy3d.constants import MICROMETER, PERCMCUBE

if TYPE_CHECKING:
    import numpy as np


# Runtime floor on every field dependence's 'v_sat * (T/300)**exp_v_sat' [cm/s] and
# clamp on the Canali 'beta * (T/300)**exp_beta'. Reaching either at a known lattice
# temperature is rejected at setup instead of being silently clamped.
V_SAT_FLOOR = 5e5
CANALI_BETA_MIN = 0.1
CANALI_BETA_MAX = 20.0
TRANSFERRED_ELECTRON_GAMMA_MIN = 2.0
TRANSFERRED_ELECTRON_GAMMA_MAX = 20.0
# Reference density [cm^-3] of the quasi-Fermi driving force when none is given.
QUASI_FERMI_REFERENCE_DENSITY = 1e10

_SURFACE_DEPENDENCE_DESCRIPTION = (
    "Surface mobility degradation near semiconductor/insulator interfaces, applied to the "
    "low-field mobility of this model. When ``None``, there is no surface degradation. Set "
    "it on both the electron and the hole mobility of a medium, or on neither. It is "
    "supported only by the accelerated solver."
)

_FIELD_DEPENDENCE_DESCRIPTION = (
    "High-field mobility model applied to the low-field mobility of this model. When "
    "``None``, the mobility does not depend on the driving force. Set it on both the "
    "electron and the hole mobility of a medium, or on neither. It is supported only by "
    "the accelerated solver."
)


class _HighFieldDependenceBase(Tidy3dBaseModel, ABC):
    """Fields and validation shared by the high-field mobility laws."""

    v_sat: PositiveFloat = Field(
        allow_inf_nan=False,
        title="Saturation velocity",
        description="Saturation velocity :math:`v_{sat}` at 300 K.",
        json_schema_extra={"units": "cm/s"},
    )

    exp_v_sat: float = Field(
        default=0.0,
        allow_inf_nan=False,
        title="Exponent for temperature dependence of the saturation velocity",
        description="Exponent of the temperature dependence of the saturation velocity, "
        "``v_sat(T) = v_sat * (T/300)**exp_v_sat``.",
    )

    driving_force: Literal["electric_field", "quasi_fermi_gradient"] = Field(
        default="electric_field",
        title="Driving force",
        description="Driving force :math:`F` of the high-field mobility. "
        "``'electric_field'`` is the effective field that drives the carrier's drift. "
        "``'quasi_fermi_gradient'`` is the gradient of the carrier's quasi-Fermi potential. "
        "At equilibrium it vanishes wherever the carrier density is well above "
        "``reference_density``, so built-in fields do not lower the mobility there. With "
        "``'quasi_fermi_gradient'``, the DC solve can take up to about twice as long.",
    )

    reference_density: PositiveFloat | None = Field(
        default=None,
        allow_inf_nan=False,
        title="Reference density",
        description="Density :math:`n_0` added to the carrier density in the quasi-Fermi "
        "potential of the ``'quasi_fermi_gradient'`` driving force. It keeps the driving "
        "force finite in depleted regions. Where the carrier density is comparable to or "
        "below it, the driving force approaches the electric field. Allowed only with "
        "``driving_force='quasi_fermi_gradient'``. When ``None``, 1e10 cm^-3 is used.",
        json_schema_extra={"units": PERCMCUBE},
    )

    @property
    def reference_density_resolved(self) -> float | None:
        """'reference_density' with its default for the quasi-Fermi driving force, or
        ``None`` for the electric field."""
        if self.driving_force != "quasi_fermi_gradient":
            return None
        if self.reference_density is None:
            return QUASI_FERMI_REFERENCE_DENSITY
        return self.reference_density


class CanaliFieldDependence(_HighFieldDependenceBase):
    """High-field velocity saturation with the extended Canali model.

    Notes
    -----
        The extended Canali model [1]_ lowers the low-field mobility :math:`\\mu_{low}`
        of the mobility model it is attached to:

        .. math::

            \\mu(F) = \\frac{\\mu_{low}}
            {\\left[1 + \\left(\\mu_{low} F / v_{sat}\\right)^\\beta\\right]^{1/\\beta}}

        The saturation velocity and the exponent depend on the lattice temperature
        :math:`T` as

        .. math::

            v_{sat}(T) = v_{sat} \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_{v}},
            \\qquad
            \\beta(T) = \\beta \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_{\\beta}}

        with :math:`\\alpha_v` given by ``exp_v_sat`` and :math:`\\alpha_\\beta` by
        ``exp_beta``.

        :math:`F` [V/cm] is the magnitude of the local driving force on the carrier,
        selected by ``driving_force``. With ``"electric_field"``, it is the effective
        field that drives the carrier's drift: the electrostatic field plus the
        contributions of band-edge and temperature gradients and, under Fermi-Dirac
        statistics, of degeneracy. With ``"quasi_fermi_gradient"``, it is the gradient
        of the carrier's quasi-Fermi potential [2]_, [3]_, [4]_, computed with the
        carrier density :math:`c` replaced by :math:`c + n_0`, where :math:`n_0` is
        ``reference_density``. Where :math:`c \\gg n_0`, this gradient vanishes at
        equilibrium, so the built-in fields of junctions and heterointerfaces do not
        lower the mobility. Where :math:`c` is comparable to or below :math:`n_0`, as
        in depleted regions, the fraction :math:`n_0 / (c + n_0)` of the
        electric-field driving force remains. With ``"quasi_fermi_gradient"``, the DC
        solve can take up to about twice as long.

        With a ``surface_dependence`` on the same mobility model, :math:`\\mu_{low}` is
        the surface-degraded mobility of :class:`LombardiSurfaceDependence`.

        When the analysis sets the lattice temperature, uniform or prescribed, the
        simulation is rejected if :math:`v_{sat}(T)` is at or below
        :math:`5 \\times 10^5` cm/s, or :math:`\\beta(T)` is outside :math:`[0.1, 20]`,
        anywhere in the device. When the lattice temperature is solved for, the solver
        holds :math:`v_{sat}(T)` and :math:`\\beta(T)` at these bounds wherever they fall
        outside them, and reports it in the log.

        The model describes a drift velocity that rises monotonically to
        :math:`v_{sat}`. For electrons in direct-gap III-V semiconductors such as GaAs,
        InGaAs and InP, whose drift velocity peaks and then decreases, use
        :class:`TransferredElectronFieldDependence`.

        The model is supported only by the accelerated solver.

        .. [1] C. Canali, G. Majni, R. Minder, and G. Ottaviani. Electron and hole
               drift velocity measurements in silicon and their empirical relation
               to electric field and temperature. IEEE Transactions on Electron
               Devices, 22(11):1045-1047, 1975. DOI: 10.1109/T-ED.1975.18267.
        .. [2] S. Selberherr. Analysis and Simulation of Semiconductor Devices.
               Springer, Vienna, 1984. DOI: 10.1007/978-3-7091-8752-4.
        .. [3] S. Selberherr, W. Hänsch, M. Seavey, and J. Slotboom. The evolution of
               the MINIMOS mobility model. Solid-State Electronics, 33(11):1425-1436,
               1990. DOI: 10.1016/0038-1101(90)90117-W.
        .. [4] T. Simlinger, H. Brech, T. Grave, and S. Selberherr. Simulation of
               submicron double-heterojunction high electron mobility transistors
               with MINIMOS-NT. IEEE Transactions on Electron Devices,
               44(5):700-707, 1997. DOI: 10.1109/16.568029.

    Example
    -------
        Silicon, with the fits of Canali et al. [1]_ evaluated at 300 K:

        >>> import tidy3d as td
        >>> canali_Si_n = td.CanaliFieldDependence(
        ...   v_sat=1.07e7,
        ...   beta=1.109,
        ...   exp_v_sat=-0.87,
        ...   exp_beta=0.66,
        ... )
        >>> canali_Si_p = td.CanaliFieldDependence(
        ...   v_sat=8.34e6,
        ...   beta=1.213,
        ...   exp_v_sat=-0.52,
        ...   exp_beta=0.17,
        ... )

        attached to the low-field mobility of each carrier:

        >>> mobility_n = td.ConstantMobilityModel(mu=1417.0, field_dependence=canali_Si_n)
        >>> mobility_p = td.ConstantMobilityModel(mu=470.5, field_dependence=canali_Si_p)
    """

    beta: float = Field(
        default=1.0,
        ge=CANALI_BETA_MIN,
        le=CANALI_BETA_MAX,
        title="Canali exponent",
        description="Canali exponent :math:`\\beta` at 300 K. "
        f"Must lie in [{CANALI_BETA_MIN}, {CANALI_BETA_MAX}].",
    )

    exp_beta: float = Field(
        default=0.0,
        allow_inf_nan=False,
        title="Exponent for temperature dependence of the Canali exponent",
        description="Exponent of the temperature dependence of the Canali exponent, "
        "``beta(T) = beta * (T/300)**exp_beta``.",
    )


class TransferredElectronFieldDependence(_HighFieldDependenceBase):
    """High-field mobility with negative differential mobility (transferred-electron effect).

    Notes
    -----
        The transferred-electron model [1]_, [2]_, [3]_ lowers the low-field mobility
        :math:`\\mu_{low}` of the mobility model it is attached to, so that the drift
        velocity peaks and then decreases toward :math:`v_{sat}`:

        .. math::

            \\mu(F) = \\frac{\\mu_{low} + \\left(v_{sat} / F\\right)
            \\left(F / F_0\\right)^\\gamma}
            {1 + \\left(F / F_0\\right)^\\gamma}

        For :math:`F \\ll F_0`, :math:`\\mu \\to \\mu_{low}`. For :math:`F \\gg F_0`, the
        drift velocity :math:`\\mu F \\to v_{sat}`. The driving force :math:`F` [V/cm] is
        selected by ``driving_force`` and defined as for :class:`CanaliFieldDependence`.
        With a ``surface_dependence`` on the same mobility model, :math:`\\mu_{low}` is
        the surface-degraded mobility of :class:`LombardiSurfaceDependence`.

        The saturation velocity depends on the lattice temperature :math:`T` as

        .. math::

            v_{sat}(T) = v_{sat} \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_{v}}

        with :math:`\\alpha_v` given by ``exp_v_sat``. :math:`F_0` and :math:`\\gamma` do
        not depend on temperature. When the analysis sets the lattice temperature,
        uniform or prescribed, the simulation is rejected if :math:`v_{sat}(T)` is at or
        below :math:`5 \\times 10^5` cm/s anywhere in the device. When the lattice
        temperature is solved for, the solver holds :math:`v_{sat}(T)` at this bound
        wherever it falls below it, and reports it in the log.

        The parameter set of [4]_ uses :math:`\\gamma = 4` for GaAs, AlAs and InAs, 3 for
        InP and 2 for GaP.

        The model is supported only by the accelerated solver.

        .. [1] J. J. Barnes, R. J. Lomax, and G. I. Haddad. Finite-element simulation
               of GaAs MESFET's with lateral doping profiles and submicron gates. IEEE
               Transactions on Electron Devices, 23(9):1042-1048, 1976.
               DOI: 10.1109/T-ED.1976.18533.
        .. [2] S. Selberherr. Analysis and Simulation of Semiconductor Devices.
               Springer, Vienna, 1984. DOI: 10.1007/978-3-7091-8752-4.
        .. [3] V. Palankovski and R. Quay. Analysis and Simulation of Heterostructure
               Devices. Springer, Vienna, 2004. DOI: 10.1007/978-3-7091-0560-3.
        .. [4] V. Palankovski. Simulation of Heterojunction Bipolar Transistors.
               Dissertation, Technische Universität Wien, 2000.

    Note
    ----
    Past the velocity peak the differential mobility is negative. The current is then
    not a monotone function of the voltage, and a current-driven contact can match
    several bias points, so sweep the voltage instead. Long, lightly doped regions
    biased past the peak can be unstable (Gunn domains), and a steady-state solution
    may not exist.

    With ``"electric_field"``, the model also acts on the built-in field of an isotype
    junction at equilibrium, where no current flows. In GaAs this field can be several
    times :math:`F_0`. It then lowers the zero-bias conductance, and the DC sweep may
    not converge. ``"quasi_fermi_gradient"`` avoids this below the velocity peak. In a
    device with such a junction, the DC solve does not converge with either driving
    force once the drift velocity reaches the peak anywhere. Without such junctions,
    transport past the peak converges with ``"electric_field"``.

    Example
    -------
        GaAs electrons at 300 K, with the parameters of [4]_:

        >>> import tidy3d as td
        >>> transferred_electron_GaAs_n = td.TransferredElectronFieldDependence(
        ...   v_sat=7.2e6,
        ...   F_0=4.0e3,
        ...   gamma=4.0,
        ...   driving_force="quasi_fermi_gradient",
        ... )

        attached to the GaAs electron lattice mobility of [4]_:

        >>> mobility_n = td.ConstantMobilityModel(
        ...   mu=8500.0,
        ...   field_dependence=transferred_electron_GaAs_n,
        ... )
    """

    F_0: PositiveFloat = Field(
        allow_inf_nan=False,
        title="Reference field",
        description="Reference field :math:`F_0` at which the high-field term takes over "
        "from the low-field mobility. The velocity peak lies close to it.",
        json_schema_extra={"units": "V/cm"},
    )

    gamma: float = Field(
        default=4.0,
        ge=TRANSFERRED_ELECTRON_GAMMA_MIN,
        le=TRANSFERRED_ELECTRON_GAMMA_MAX,
        title="Transition exponent",
        description="Exponent :math:`\\gamma` of the transition from the low-field to the "
        "high-field branch. "
        f"Must lie in [{TRANSFERRED_ELECTRON_GAMMA_MIN}, {TRANSFERRED_ELECTRON_GAMMA_MAX}].",
    )


FieldDependenceType = CanaliFieldDependence | TransferredElectronFieldDependence


class LombardiSurfaceDependence(Tidy3dBaseModel):
    """Surface mobility degradation with the Lombardi model.

    Notes
    -----
        The Lombardi model [1]_ adds acoustic-phonon and surface-roughness scattering at
        semiconductor/insulator interfaces to the low-field mobility :math:`\\mu_b` of the
        mobility model it is attached to:

        .. math::

            \\frac{1}{\\mu} = \\frac{1}{\\mu_b}
            + \\frac{D}{\\mu_{ac}} + \\frac{D}{\\mu_{sr}},
            \\qquad
            D = \\operatorname{sech}\\left(\\left(d / l_{crit}\\right)^2\\right)

        with

        .. math::

            \\mu_{ac} = \\frac{B}{E_\\perp}
            + \\frac{C \\left(N / 1\\,\\text{cm}^{-3}\\right)^{\\lambda}}
            {\\left(T / 300\\,\\text{K}\\right)^{k} E_\\perp^{1/3}},
            \\qquad
            \\mu_{sr} = \\frac{\\delta}{E_\\perp^{\\gamma}}

        where :math:`N = N_d + N_a` is the total doping concentration, :math:`T` the
        lattice temperature and :math:`d` the distance to the nearest
        semiconductor/insulator interface. The weight :math:`D` is the surface-to-bulk
        transition of [2]_. It stays close to 1 across the inversion layer and vanishes
        beyond a few :math:`l_{crit}`.

        :math:`E_\\perp` [V/cm] is the component, along the direction toward the nearest
        interface, of the field that drives the carrier: the electrostatic field plus
        the contributions of band-edge and temperature gradients. Under Fermi-Dirac
        statistics it does not include the degeneracy contribution. Only a field that
        pushes the carrier toward the interface lowers its mobility. Where the nearest
        interface changes, as across the bisector of a corner or at the middle of a film
        between two insulators, the direction of :math:`E_\\perp`, and with it the
        mobility, can change abruptly.

        With a ``field_dependence`` on the same mobility model, :math:`\\mu` is the
        low-field input of the high-field model. With the ``"electric_field"`` driving
        force, the high-field model sees the driving field :math:`\\mathbf{F}` with the
        share :math:`D` of its interface-normal component removed,
        :math:`F = |\\mathbf{F} - D (\\mathbf{F} \\cdot \\hat{n}) \\hat{n}|`, where
        :math:`\\hat{n}` is the unit vector toward the nearest interface. With the
        ``"quasi_fermi_gradient"`` driving force, the whole quasi-Fermi gradient drives
        the high-field model [2]_.

        In a simulation without an insulator medium the model has no effect, and the
        simulation warns about it.

        The model is supported only by the accelerated solver.

        .. [1] C. Lombardi, S. Manzini, A. Saporito, and M. Vanzi. A physically based
               mobility model for numerical simulation of nonplanar devices. IEEE
               Transactions on Computer-Aided Design of Integrated Circuits and
               Systems, 7(11):1164-1171, 1988. DOI: 10.1109/43.9186.
        .. [2] S. Selberherr, W. Hänsch, M. Seavey, and J. Slotboom. The evolution of
               the MINIMOS mobility model. Solid-State Electronics, 33(11):1425-1436,
               1990. DOI: 10.1016/0038-1101(90)90117-W.
        .. [3] V. Palankovski. Simulation of Heterojunction Bipolar Transistors.
               Dissertation, Technische Universität Wien, 2000.

    Example
    -------
        The silicon parameters of [1]_ (Tables I and II), with :math:`C` divided by
        300 K for the :math:`T / 300\\,\\text{K}` scaling. The hole :math:`B` is the
        :math:`9.925 \\times 10^6` cm/s of [3]_ (Table 3.26). Table II of [1]_ prints
        :math:`9.93 \\times 10^7` cm/s.

        >>> import tidy3d as td
        >>> lombardi_Si_n = td.LombardiSurfaceDependence(
        ...   B=4.75e7,
        ...   C=580.0,
        ...   exp_N=0.125,
        ...   delta=5.82e14,
        ... )
        >>> lombardi_Si_p = td.LombardiSurfaceDependence(
        ...   B=9.925e6,
        ...   C=2947.0,
        ...   exp_N=0.0317,
        ...   delta=2.05e14,
        ... )

        attached to the bulk mobility of [1]_ (Table I), a :class:`MasettiMobility`:

        >>> mobility_n = td.MasettiMobility(
        ...   mu_max=1417.0,
        ...   mu_0=52.2,
        ...   mu_1=43.4,
        ...   Cr=9.68e16,
        ...   Cs=3.43e20,
        ...   alpha=0.68,
        ...   beta=2.0,
        ...   exp_max=-2.5,
        ...   exp_0=0.0,
        ...   surface_dependence=lombardi_Si_n,
        ... )
    """

    B: PositiveFloat = Field(
        allow_inf_nan=False,
        title="Acoustic-phonon coefficient",
        description="Coefficient :math:`B` of the field-limited acoustic-phonon term.",
        json_schema_extra={"units": "cm/s"},
    )

    C: NonNegativeFloat = Field(
        allow_inf_nan=False,
        title="Doping-dependent acoustic-phonon coefficient",
        description="Coefficient :math:`C` of the doping- and temperature-dependent "
        "acoustic-phonon term at 300 K.",
        json_schema_extra={"units": "cm^(5/3)/(V^(2/3) s)"},
    )

    exp_N: NonNegativeFloat = Field(
        allow_inf_nan=False,
        title="Doping exponent",
        description="Exponent :math:`\\lambda` of the doping dependence of the "
        "acoustic-phonon term.",
    )

    exp_T: float = Field(
        default=1.0,
        allow_inf_nan=False,
        title="Temperature exponent",
        description="Exponent :math:`k` of the temperature dependence of the doping- and "
        "temperature-dependent acoustic-phonon term, which scales as ``(T/300)**(-exp_T)``.",
    )

    delta: PositiveFloat = Field(
        allow_inf_nan=False,
        title="Surface-roughness coefficient",
        description="Coefficient :math:`\\delta` of the surface-roughness term.",
        json_schema_extra={"units": "cm^2/V-s (V/cm)^exp_E"},
    )

    exp_E: float = Field(
        default=2.0,
        ge=1.0,
        allow_inf_nan=False,
        title="Surface-roughness field exponent",
        description="Exponent :math:`\\gamma` of the transverse-field dependence of the "
        "surface-roughness term. Must be at least 1.",
    )

    l_crit: PositiveFloat = Field(
        default=0.01,
        allow_inf_nan=False,
        title="Decay length",
        description="Length :math:`l_{crit}` of the surface weight "
        ":math:`D = \\operatorname{sech}((d / l_{crit})^2)`, where :math:`d` is the "
        "distance to the nearest semiconductor/insulator interface.",
        json_schema_extra={"units": MICROMETER},
    )


class ConstantMobilityModel(Tidy3dBaseModel):
    """Constant low-field mobility.

    Notes
    -----
        The mobility does not depend on doping or temperature. A ``field_dependence``
        can be attached.

        Supported by both the accelerated solver and the legacy solver
        (``use_accelerated_solver=False``). A ``field_dependence`` requires the
        accelerated solver.

    Example
    -------
        >>> import tidy3d as td
        >>> mobility_model = td.ConstantMobilityModel(mu=1500)
    """

    mu: NonNegativeFloat = Field(
        title="Mobility",
        description="Carrier mobility.",
        json_schema_extra={"units": "cm²/V-s"},
    )

    field_dependence: FieldDependenceType | None = Field(
        default=None,
        discriminator=TYPE_TAG_STR,
        title="High-field mobility dependence",
        description=_FIELD_DEPENDENCE_DESCRIPTION,
    )


class CaugheyThomasMobility(Tidy3dBaseModel):
    """Caughey-Thomas doping- and temperature-dependent low-field mobility.

    Notes
    -----
        The low-field mobility has the doping dependence of Caughey and Thomas [1]_,
        and each parameter has a power-law temperature dependence, as in Arora et
        al. [2]_:

        .. math::

            \\mu = \\mu_{min}(T) + \\frac{\\mu_{max}(T) - \\mu_{min}(T)}
            {1 + \\left(N / N_{ref}(T)\\right)^{\\alpha_N(T)}}

        with

        .. math::

            \\mu_{min}(T) = \\mu_{min} \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_1},
            \\qquad
            \\mu_{max}(T) = \\mu_{max} \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_2},

            N_{ref}(T) = N_{ref} \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_3},
            \\qquad
            \\alpha_N(T) = \\alpha_N \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_4}

        where :math:`N = N_d + N_a` is the total doping concentration and :math:`T` the
        lattice temperature.

        .. list-table::
           :widths: 25 25 75
           :header-rows: 1

           * - Symbol
             - Parameter Name
             - Description
           * - :math:`\\mu_{min}`
             - ``mu_min``
             - Mobility at high doping, at 300 K
           * - :math:`\\mu_{max}`
             - ``mu``
             - Mobility at low doping, at 300 K
           * - :math:`N_{ref}`
             - ``ref_N``
             - Reference doping at 300 K
           * - :math:`\\alpha_N`
             - ``exp_N``
             - Doping exponent at 300 K
           * - :math:`\\alpha_1`
             - ``exp_1``
             - Temperature exponent of ``mu_min``
           * - :math:`\\alpha_2`
             - ``exp_2``
             - Temperature exponent of ``mu``
           * - :math:`\\alpha_3`
             - ``exp_3``
             - Temperature exponent of ``ref_N``
           * - :math:`\\alpha_4`
             - ``exp_4``
             - Temperature exponent of ``exp_N``

        A high-field model (:class:`CanaliFieldDependence` or
        :class:`TransferredElectronFieldDependence`) can be attached through
        ``field_dependence``, and surface degradation near insulator interfaces
        (:class:`LombardiSurfaceDependence`) through ``surface_dependence``.

        Supported by both the accelerated solver and the legacy solver
        (``use_accelerated_solver=False``). A ``field_dependence`` or
        ``surface_dependence`` requires the accelerated solver.

        .. [1] D. M. Caughey and R. E. Thomas. Carrier mobilities in silicon
               empirically related to doping and field. Proceedings of the IEEE,
               55(12):2192-2193, 1967. DOI: 10.1109/PROC.1967.6123.
        .. [2] N. D. Arora, J. R. Hauser, and D. J. Roulston. Electron and hole
               mobilities in silicon as a function of concentration and temperature.
               IEEE Transactions on Electron Devices, 29(2):292-295, 1982.
               DOI: 10.1109/T-ED.1982.20698.
        .. [3] G. Masetti, M. Severi, and S. Solmi. Modeling of carrier mobility against
               carrier concentration in arsenic-, phosphorus-, and boron-doped silicon.
               IEEE Transactions on Electron Devices, 30(7):764-769, 1983.
               DOI: 10.1109/T-ED.1983.21207.

    Example
    -------
        Silicon, with the 300 K doping parameters (``mu_min``, ``mu``, ``ref_N``,
        ``exp_N``) of Masetti et al. [3]_ for arsenic-doped (electrons) and boron-doped
        (holes) silicon, and the temperature exponents of Arora et al. [2]_:

        >>> import tidy3d as td
        >>> mobility_Si_n = td.CaugheyThomasMobility(
        ...   mu_min=52.2,
        ...   mu=1417.0,
        ...   ref_N=9.68e16,
        ...   exp_N=0.68,
        ...   exp_1=-0.57,
        ...   exp_2=-2.33,
        ...   exp_3=2.4,
        ...   exp_4=-0.146,
        ... )
        >>> mobility_Si_p = td.CaugheyThomasMobility(
        ...   mu_min=44.9,
        ...   mu=470.5,
        ...   ref_N=2.23e17,
        ...   exp_N=0.719,
        ...   exp_1=-0.57,
        ...   exp_2=-2.23,
        ...   exp_3=2.4,
        ...   exp_4=-0.146,
        ... )
    """

    # mobilities
    mu_min: PositiveFloat = Field(
        title="Minimum mobility",
        description="Mobility :math:`\\mu_{min}` at high doping, at 300 K.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    mu: PositiveFloat = Field(
        title="Maximum mobility",
        description="Mobility :math:`\\mu_{max}` at low doping, at 300 K.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    # thermal exponent for reference mobility
    exp_2: float = Field(
        title="Exponent of thermal dependence of maximum mobility.",
        description="Exponent :math:`\\alpha_2` of the temperature dependence of ``mu``.",
    )

    # doping exponent
    exp_N: PositiveFloat = Field(
        title="Exponent for doping dependence of mobility.",
        description="Doping exponent :math:`\\alpha_N` at 300 K.",
    )

    # reference doping
    ref_N: PositiveFloat = Field(
        title="Reference doping",
        description="Reference doping :math:`N_{ref}` at 300 K.",
        json_schema_extra={"units": PERCMCUBE},
    )

    # temperature exponent
    exp_1: float = Field(
        title="Exponent of thermal dependence of minimum mobility.",
        description="Exponent :math:`\\alpha_1` of the temperature dependence of ``mu_min``.",
    )

    exp_3: float = Field(
        title="Exponent of thermal dependence of reference doping.",
        description="Exponent :math:`\\alpha_3` of the temperature dependence of ``ref_N``.",
    )

    exp_4: float = Field(
        title="Exponent of thermal dependence of the doping exponent.",
        description="Exponent :math:`\\alpha_4` of the temperature dependence of ``exp_N``.",
    )

    field_dependence: FieldDependenceType | None = Field(
        default=None,
        discriminator=TYPE_TAG_STR,
        title="High-field mobility dependence",
        description=_FIELD_DEPENDENCE_DESCRIPTION,
    )

    surface_dependence: LombardiSurfaceDependence | None = Field(
        default=None,
        title="Surface mobility dependence",
        description=_SURFACE_DEPENDENCE_DESCRIPTION,
    )

    def _low_field_mobility(self, doping: np.ndarray, temperature: float) -> np.ndarray:
        """Low-field mobility [cm^2/V-s] at the given doping [cm^-3] and temperature [K]."""
        scale = temperature / 300.0
        mu_min = self.mu_min * scale**self.exp_1
        mu_max = self.mu * scale**self.exp_2
        ref_N = self.ref_N * scale**self.exp_3
        exp_N = self.exp_N * scale**self.exp_4
        return mu_min + (mu_max - mu_min) / (1.0 + (doping / ref_N) ** exp_N)


class MasettiMobility(Tidy3dBaseModel):
    """Masetti doping- and temperature-dependent low-field mobility.

    Notes
    -----
        The low-field mobility has the doping dependence of Masetti et al. [1]_, with
        power-law temperature dependences of the plateau and of the floors:

        .. math::

            \\mu(N,T) =
            \\mu_0\\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\gamma_0} e^{-P_c/N}
            + \\frac{
                \\mu_{max}\\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\gamma_{max}}
                - \\mu_{min2}\\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\gamma_0}}
                {1 + \\left(N/C_r\\right)^{\\alpha}}
            - \\frac{\\mu_1}{1 + \\left(C_s/N\\right)^{\\beta}}

        where :math:`N = N_d + N_a` is the total doping concentration and :math:`T` the
        lattice temperature. :math:`\\mu_1`, :math:`P_c`, :math:`C_r`, :math:`C_s`,
        :math:`\\alpha` and :math:`\\beta` do not depend on temperature. The defaults
        :math:`P_c = 0` and :math:`\\mu_{min2} = \\mu_0` give the form Masetti et al. fit
        to arsenic- and phosphorus-doped silicon. Their boron-doped silicon fit uses
        :math:`P_c > 0` and :math:`\\mu_{min2} = 0`.

        The model is rejected unless :math:`\\mu_1 < \\mu_0` and
        :math:`\\mu_{min2} < \\mu_{max}`. A simulation is also rejected if the high-doping
        limit :math:`\\mu_0 (T / 300\\,\\text{K})^{\\gamma_0} - \\mu_1` is not positive at
        the lattice temperature the analysis sets, uniform or prescribed, or, when the
        lattice temperature is solved for, at 300 K or at the temperature of a thermal
        boundary condition. Where the mobility is still not positive during the solve,
        the solver sets it to zero there and reports it in the log.

        .. list-table::
           :widths: 25 25 75
           :header-rows: 1

           * - Symbol
             - Parameter Name
             - Description
           * - :math:`\\mu_{max}`
             - ``mu_max``
             - Low-doping plateau at 300 K
           * - :math:`\\mu_0`
             - ``mu_0``
             - Mid-doping floor at 300 K
           * - :math:`\\mu_{min2}`
             - ``mu_min2``
             - Floor subtracted from the plateau in the transition term, at 300 K
           * - :math:`\\mu_1`
             - ``mu_1``
             - Amplitude of the high-doping term
           * - :math:`P_c`
             - ``Pc``
             - Low-doping cutoff of the :math:`\\mu_0` floor
           * - :math:`C_r`
             - ``Cr``
             - Transition doping
           * - :math:`C_s`
             - ``Cs``
             - Onset doping of the high-doping term
           * - :math:`\\alpha`
             - ``alpha``
             - Exponent of the transition term
           * - :math:`\\beta`
             - ``beta``
             - Exponent of the high-doping term
           * - :math:`\\gamma_{max}`
             - ``exp_max``
             - Temperature exponent of ``mu_max``
           * - :math:`\\gamma_0`
             - ``exp_0``
             - Temperature exponent of ``mu_0`` and ``mu_min2``

        The electron and hole mobilities of a medium must both be ``MasettiMobility``.
        The model is supported only by the accelerated solver.

        .. [1] G. Masetti, M. Severi, and S. Solmi. Modeling of carrier mobility against
               carrier concentration in arsenic-, phosphorus-, and boron-doped silicon.
               IEEE Transactions on Electron Devices, 30(7):764-769, 1983.
               DOI: 10.1109/T-ED.1983.21207.
        .. [2] C. Lombardi, S. Manzini, A. Saporito, and M. Vanzi. A physically based
               mobility model for numerical simulation of nonplanar devices. IEEE
               Transactions on Computer-Aided Design of Integrated Circuits and
               Systems, 7(11):1164-1171, 1988. DOI: 10.1109/43.9186.

    Example
    -------
        Silicon, with the arsenic-doped (electrons) and boron-doped (holes) sets of
        Masetti et al. [1]_ and the temperature exponents of the plateau of Lombardi
        et al. [2]_ (Tables I and II), which keep the floors constant:

        >>> import tidy3d as td
        >>> mobility_Si_n = td.MasettiMobility(
        ...   mu_max=1417.0,
        ...   mu_0=52.2,
        ...   mu_1=43.4,
        ...   Cr=9.68e16,
        ...   Cs=3.43e20,
        ...   alpha=0.68,
        ...   beta=2.0,
        ...   exp_max=-2.5,
        ...   exp_0=0.0,
        ... )
        >>> mobility_Si_p = td.MasettiMobility(
        ...   mu_max=470.5,
        ...   mu_0=44.9,
        ...   mu_min2=0.0,
        ...   mu_1=29.0,
        ...   Pc=9.23e16,
        ...   Cr=2.23e17,
        ...   Cs=6.10e20,
        ...   alpha=0.719,
        ...   beta=2.0,
        ...   exp_max=-2.2,
        ...   exp_0=0.0,
        ... )
    """

    mu_max: PositiveFloat = Field(
        title="Maximum mobility",
        description="Low-doping plateau :math:`\\mu_{max}` at 300 K.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    mu_0: PositiveFloat = Field(
        title="Reference low mobility",
        description="Mid-doping floor :math:`\\mu_0` at 300 K. Must be larger than ``mu_1``.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    mu_min2: NonNegativeFloat | None = Field(
        default=None,
        title="Transition-term low mobility",
        description="Floor :math:`\\mu_{min2}` subtracted from ``mu_max`` in the transition "
        "term, at 300 K. It scales with temperature through ``exp_0`` and must be smaller "
        "than ``mu_max``. When ``None``, it equals ``mu_0``.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    mu_1: NonNegativeFloat = Field(
        title="Clustering mobility",
        description="Amplitude :math:`\\mu_1` of the high-doping term. It does not depend on "
        "temperature.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    Pc: NonNegativeFloat = Field(
        default=0.0,
        title="Cutoff doping",
        description="Low-doping cutoff :math:`P_c` of the ``mu_0`` floor, which is weighted "
        "by ``exp(-Pc/N)``. Zero disables the cutoff.",
        json_schema_extra={"units": PERCMCUBE},
    )

    Cr: PositiveFloat = Field(
        title="Transition doping",
        description="Doping :math:`C_r` of the transition from the plateau to the floor.",
        json_schema_extra={"units": PERCMCUBE},
    )

    Cs: PositiveFloat = Field(
        title="Clustering doping",
        description="Onset doping :math:`C_s` of the high-doping term.",
        json_schema_extra={"units": PERCMCUBE},
    )

    alpha: PositiveFloat = Field(
        title="Doping exponent",
        description="Exponent :math:`\\alpha` of the transition term.",
    )

    beta: PositiveFloat = Field(
        title="Clustering exponent",
        description="Exponent :math:`\\beta` of the high-doping term.",
    )

    exp_max: float = Field(
        title="Exponent for maximum mobility temperature dependence.",
        description="Exponent :math:`\\gamma_{max}` of the temperature dependence of ``mu_max``.",
    )

    exp_0: float = Field(
        title="Exponent for low mobility temperature dependence.",
        description="Exponent :math:`\\gamma_0` of the temperature dependence of ``mu_0`` "
        "and ``mu_min2``.",
    )

    field_dependence: FieldDependenceType | None = Field(
        default=None,
        discriminator=TYPE_TAG_STR,
        title="High-field mobility dependence",
        description=_FIELD_DEPENDENCE_DESCRIPTION,
    )

    surface_dependence: LombardiSurfaceDependence | None = Field(
        default=None,
        title="Surface mobility dependence",
        description=_SURFACE_DEPENDENCE_DESCRIPTION,
    )

    @property
    def mu_min2_resolved(self) -> float:
        """'mu_min2', or 'mu_0' when it is not set."""
        return self.mu_0 if self.mu_min2 is None else self.mu_min2


class AlloyMobility(Tidy3dBaseModel):
    """Low-field carrier mobility of a III-V alloy, interpolated between two end members.

    Notes
    -----
        The mobility of an alloy :math:`A_{1-x}B_x` is the harmonic interpolation of the
        end-member mobilities plus an alloy-scattering term [1]_, [2]_:

        .. math::

            \\frac{1}{\\mu(N,T)} = \\frac{1-x}{\\mu_{x0}(N,T)} + \\frac{x}{\\mu_{x1}(N,T)}
            + \\frac{x(1-x)}{\\mu_{alloy}}

        where :math:`\\mu_{x0}` and :math:`\\mu_{x1}` are the :class:`CaugheyThomasMobility`
        of the end members :math:`A` (:math:`x = 0`) and :math:`B` (:math:`x = 1`). Both
        are evaluated at the total doping concentration :math:`N = N_d + N_a` and the
        lattice temperature :math:`T` of the alloy. The alloy term vanishes at both end
        members. A positive :math:`\\mu_{alloy}` lowers the mobility, and a negative one
        raises it. An end member can itself be an alloy with its own
        :class:`CaugheyThomasMobility` fit, for example InGaAsP lattice-matched to InP as
        an interpolation between InP and In0.53Ga0.47As.

        For electrons the model describes one conduction-band valley. It holds only where
        that valley dominates transport, such as the :math:`\\Gamma` valley of
        :math:`\\mathrm{Al}_x\\mathrm{Ga}_{1-x}\\mathrm{As}` for :math:`x < 0.45`.

        A negative :math:`\\mu_{alloy}` can make :math:`1/\\mu` zero or negative, mostly at
        low temperature and low doping. The simulation is rejected if this happens at the
        lattice temperature the analysis sets, uniform or prescribed, or, when the lattice
        temperature is solved for, between 300 K and the temperatures of the thermal
        boundary conditions. If a solved
        lattice temperature still makes :math:`1/\\mu` non-positive, the solver stops with
        an error.

        .. list-table::
           :widths: 25 25 75
           :header-rows: 1

           * - Symbol
             - Parameter Name
             - Description
           * - :math:`\\mu_{x0}`
             - ``mobility_x0``
             - Mobility of the :math:`x = 0` end member
           * - :math:`\\mu_{x1}`
             - ``mobility_x1``
             - Mobility of the :math:`x = 1` end member
           * - :math:`x`
             - ``mole_fraction``
             - Mole fraction of the :math:`x = 1` end member
           * - :math:`\\mu_{alloy}`
             - ``mu_alloy``
             - Alloy-scattering (bowing) mobility

        The electron and hole mobilities of a medium must both be ``AlloyMobility``, with
        the same ``mole_fraction``. The model is supported only by the accelerated solver.

        .. [1] V. Palankovski and R. Quay. Analysis and Simulation of Heterostructure
               Devices. Springer, Vienna, 2004. DOI: 10.1007/978-3-7091-0560-3.
        .. [2] V. Palankovski. Simulation of Heterojunction Bipolar Transistors.
               Dissertation, Technische Universität Wien, 2000.

    Example
    -------
        In0.53Ga0.47As electrons, with the GaAs and InAs electron parameters of [2]_
        (Tables 3.21 and 3.22):

        >>> import tidy3d as td
        >>> mobility_GaAs_n = td.CaugheyThomasMobility(
        ...   mu_min=800.0,
        ...   mu=8500.0,
        ...   ref_N=1e17,
        ...   exp_N=0.5,
        ...   exp_1=-0.9,
        ...   exp_2=-2.2,
        ...   exp_3=6.2,
        ...   exp_4=0.0,
        ... )
        >>> mobility_InAs_n = td.CaugheyThomasMobility(
        ...   mu_min=11700.0,
        ...   mu=32500.0,
        ...   ref_N=4.4e16,
        ...   exp_N=0.5,
        ...   exp_1=-0.33,
        ...   exp_2=-1.7,
        ...   exp_3=3.6,
        ...   exp_4=0.0,
        ... )
        >>> mobility_InGaAs_n = td.AlloyMobility(
        ...   mobility_x0=mobility_GaAs_n,
        ...   mobility_x1=mobility_InAs_n,
        ...   mole_fraction=0.53,
        ... )
    """

    mobility_x0: CaugheyThomasMobility = Field(
        title="End-member mobility at mole fraction 0",
        description="Low-field mobility of the end member at ``mole_fraction = 0``. "
        "It must not set ``field_dependence`` or ``surface_dependence``. Set them on the "
        "``AlloyMobility`` instead.",
    )

    mobility_x1: CaugheyThomasMobility = Field(
        title="End-member mobility at mole fraction 1",
        description="Low-field mobility of the end member at ``mole_fraction = 1``. "
        "It must not set ``field_dependence`` or ``surface_dependence``. Set them on the "
        "``AlloyMobility`` instead.",
    )

    mole_fraction: float = Field(
        ge=0.0,
        le=1.0,
        title="Mole fraction",
        description="Mole fraction :math:`x` of the ``mobility_x1`` end member. It must be "
        "the same for the electron and the hole mobility of a medium.",
    )

    mu_alloy: float | None = Field(
        default=None,
        allow_inf_nan=False,
        title="Alloy-scattering mobility",
        description="Alloy-scattering (bowing) mobility :math:`\\mu_{alloy}`. Positive values "
        "lower the alloy mobility, negative values raise it. When ``None``, there is no "
        "alloy-scattering term. Must not be zero.",
        json_schema_extra={"units": "cm^2/V-s"},
    )

    field_dependence: FieldDependenceType | None = Field(
        default=None,
        discriminator=TYPE_TAG_STR,
        title="High-field mobility dependence",
        description=_FIELD_DEPENDENCE_DESCRIPTION,
    )

    surface_dependence: LombardiSurfaceDependence | None = Field(
        default=None,
        title="Surface mobility dependence",
        description=_SURFACE_DEPENDENCE_DESCRIPTION,
    )

    def _inverse_low_field_mobility(self, doping: np.ndarray, temperature: float) -> np.ndarray:
        """Inverse low-field mobility [V-s/cm^2], whose sign tells whether the mobility is valid."""
        inverse = (1.0 - self.mole_fraction) / self.mobility_x0._low_field_mobility(
            doping, temperature
        ) + self.mole_fraction / self.mobility_x1._low_field_mobility(doping, temperature)
        if self.mu_alloy is not None:
            inverse = inverse + self.mole_fraction * (1.0 - self.mole_fraction) / self.mu_alloy
        return inverse
