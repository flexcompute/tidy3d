"""Defines charge media."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat, field_validator, model_validator

from tidy3d._runtime import always_validate
from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.data.data_array import SpatialDataArray
from tidy3d.components.material.tensor import AbstractPrincipalAxesTensor
from tidy3d.components.tcad.doping import ConstantDoping, DopingBoxType
from tidy3d.components.tcad.ionization import DopantIonizationModelType, MultiSiteIonization
from tidy3d.components.tcad.types import (
    AlloyMobility,
    BandGapNarrowingModelType,
    ConstantEffectiveDOS,
    ConstantEnergyBandGap,
    EffectiveDOSModelType,
    EnergyBandGapModelType,
    MobilityModelType,
    RecombinationModelType,
)
from tidy3d.components.types import TYPE_TAG_STR
from tidy3d.components.types.base import discriminated_union
from tidy3d.components.viz import VisualizationSpec
from tidy3d.constants import CONDUCTIVITY, ELECTRON_VOLT, PERCMCUBE, PERMITTIVITY, fp_eps
from tidy3d.exceptions import ValidationError
from tidy3d.log import log

if TYPE_CHECKING:
    from pydantic import ValidationInfo

    from tidy3d.compat import Self
    from tidy3d.components.types import PermittivityComponent


class AnisotropicPermittivity(AbstractPrincipalAxesTensor):
    """Anisotropic (tensor) relative permittivity of a charge medium.

    Notes
    -----
    Specified by the principal permittivities ``xx``, ``yy``, ``zz`` along local axes, plus an
    optional ``rotation`` that orients those axes in the global frame. The resulting tensor is
    symmetric with every eigenvalue at least 1, and the electric displacement is
    :math:`\\mathbf{D} = \\varepsilon_0 \\varepsilon \\mathbf{E}`.

    The global tensor is :math:`R \\, \\mathrm{diag}(xx, yy, zz) \\, R^T`, with :math:`R` the
    active (counter-clockwise) rotation of ``rotation``, so local axis :math:`i` points along
    :math:`R e_i`. For example, ``RotationAroundAxis(axis=2, angle=theta)`` turns the local x-axis
    by ``theta`` from +x towards +y, which gives a positive ``xy`` component when ``xx > yy``.

    Use :meth:`from_components` to build an instance from the six symmetric components in the
    global frame.

    An anisotropic permittivity is supported only in charge simulations on the accelerated
    solver. The legacy solver, selected with ``use_accelerated_solver=False``, and conduction
    simulations reject it. Reflection ``symmetry`` along an axis is rejected when the tensor
    couples that axis to the others. In a 2D simulation, the components along the zero-size
    axis do not enter the solution.

    Example
    -------
    >>> from tidy3d import RotationAroundAxis
    >>> eps = AnisotropicPermittivity(xx=20.0, yy=20.0, zz=10.0)
    >>> tilted = AnisotropicPermittivity(
    ...     xx=20.0, yy=5.0, zz=10.0, rotation=RotationAroundAxis(axis=2, angle=0.5)
    ... )
    >>> eps = AnisotropicPermittivity.from_components(exx=20.0, eyy=15.0, ezz=10.0, exy=2.0)
    """

    xx: float = Field(
        ge=1.0,
        title="Principal permittivity xx",
        description="Principal relative permittivity along the local x-axis.",
        json_schema_extra={"units": PERMITTIVITY},
    )
    yy: float = Field(
        ge=1.0,
        title="Principal permittivity yy",
        description="Principal relative permittivity along the local y-axis.",
        json_schema_extra={"units": PERMITTIVITY},
    )
    zz: float = Field(
        ge=1.0,
        title="Principal permittivity zz",
        description="Principal relative permittivity along the local z-axis.",
        json_schema_extra={"units": PERMITTIVITY},
    )

    @classmethod
    def from_components(
        cls,
        exx: float,
        eyy: float,
        ezz: float,
        exy: float = 0.0,
        exz: float = 0.0,
        eyz: float = 0.0,
    ) -> AnisotropicPermittivity:
        """Build from the six symmetric tensor components in the global frame.

        The components define the symmetric matrix ``[[exx, exy, exz], [exy, eyy, eyz],
        [exz, eyz, ezz]]``, whose eigenvalues must all be at least 1. It is diagonalized into
        principal permittivities (its eigenvalues) plus a ``rotation`` orienting the principal
        axes. The principal values come out sorted ascending, so ``xx`` is the smallest
        eigenvalue rather than ``exx``.

        Parameters
        ----------
        exx : float
            ``xx`` component of the permittivity tensor.
        eyy : float
            ``yy`` component of the permittivity tensor.
        ezz : float
            ``zz`` component of the permittivity tensor.
        exy : float = 0.0
            Off-diagonal ``xy`` (= ``yx``) component.
        exz : float = 0.0
            Off-diagonal ``xz`` (= ``zx``) component.
        eyz : float = 0.0
            Off-diagonal ``yz`` (= ``zy``) component.

        Example
        -------
        >>> eps = AnisotropicPermittivity.from_components(exx=20.0, eyy=15.0, ezz=10.0, exy=2.0)
        >>> eps.xx
        10.0
        """
        eigvals, rotation = cls._diagonalize(exx, eyy, ezz, exy, exz, eyz)
        # Same tolerance as 'FullyAnisotropicMedium'.
        if np.any(eigvals < 1.0 - fp_eps):
            raise ValidationError(
                "'AnisotropicPermittivity.from_components' requires a permittivity tensor whose "
                f"eigenvalues are all at least 1, but the provided components give {eigvals}."
            )
        # The principal-value fields require at least 1.
        eigvals = np.maximum(eigvals, 1.0)
        return cls(
            xx=float(eigvals[0]),
            yy=float(eigvals[1]),
            zz=float(eigvals[2]),
            rotation=rotation,
        )


# Fields that charge media do not have but files may carry, with the values that mean unset.
_REMOVED_OPTICAL_FIELDS = {
    "frequency_range": None,
    "allow_gain": False,
    "nonlinear_spec": None,
    "modulation_spec": None,
}


class AbstractChargeMedium(Tidy3dBaseModel):
    """Abstract charge medium with a frequency-independent permittivity, scalar or tensor."""

    name: str | None = Field(
        default=None, title="Name", description="Optional unique name for medium."
    )

    viz_spec: VisualizationSpec | None = Field(
        default=None,
        title="Visualization Specification",
        description="Plotting specification for visualizing medium.",
    )

    permittivity: Annotated[float, Field(ge=1.0)] | AnisotropicPermittivity = Field(
        default=1.0,
        title="Permittivity",
        description="Relative permittivity: a scalar of at least 1, or an "
        ":class:`.AnisotropicPermittivity`.",
        json_schema_extra={"units": PERMITTIVITY},
    )

    @property
    def charge(self) -> Self:
        """
        This means that a charge medium has been defined inherently within this solver medium.
        This provides interconnection with the :class:`~tidy3d.MultiPhysicsMedium` higher-dimensional classes.
        """
        return self

    @property
    def electrical(self) -> None:
        return None

    @property
    def heat(self) -> None:
        return None

    @property
    def heat_spec(self) -> None:
        return None

    @property
    def optical(self) -> None:
        return None

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_optical_fields(cls, data: Any, info: ValidationInfo) -> Any:
        """Drop the optical-medium fields that loaded files may carry.

        A set ``heat_spec`` is rejected on any construction, to point at ``MultiPhysicsMedium``.
        The other fields are dropped only on file loads (the ``from_file`` context); in-memory
        construction still raises via ``extra="forbid"``. An empty mapping counts as unset.
        """
        if not isinstance(data, dict):
            return data
        if data.get("heat_spec"):
            raise ValueError(
                f"'{cls.__name__}' does not accept 'heat_spec'. To combine heat and charge "
                "properties, use 'MultiPhysicsMedium(heat=..., charge=...)'."
            )
        if not (info.context or {}).get("from_file"):
            return data
        data = {key: val for key, val in data.items() if key != "heat_spec"}
        for name, default in _REMOVED_OPTICAL_FIELDS.items():
            value = data.pop(name, default)
            if value != default and value != {}:
                log.warning(f"'{cls.__name__}' has no field '{name}'; the loaded value is ignored.")
        return data

    def _static_eps_plot(self, eps_component: PermittivityComponent | None = None) -> float:
        """Relative permittivity for plotting, independent of frequency.

        Parameters
        ----------
        eps_component : PermittivityComponent | None = None
            Component of the permittivity tensor in the global frame, e.g. ``"xx"`` or ``"xy"``.
            Defaults to ``None``, which returns the average of the diagonal values.

        Returns
        -------
        float
            Element ``eps_component`` of the relative permittivity tensor.
        """
        eps = self.permittivity
        matrix = eps.matrix if isinstance(eps, AnisotropicPermittivity) else eps * np.eye(3)
        if eps_component is None:
            return float(np.trace(matrix) / 3)
        row, col = ("xyz".index(axis) for axis in eps_component)
        return float(matrix[row, col])


class ChargeInsulatorMedium(AbstractChargeMedium):
    """
    Insulating medium. A charge simulation solves the Poisson equation in an insulator, which
    holds no free carriers. A conduction simulation does not solve for the potential in it.

    Example
    -------
    >>> import tidy3d as td
    >>> solid = td.ChargeInsulatorMedium()
    >>> solid2 = td.ChargeInsulatorMedium(permittivity=1.1)

    Note
    ----
        The relative permittivity :math:`\\varepsilon` defaults to 1.
    """


class ChargeConductorMedium(AbstractChargeMedium):
    """Conductor medium for conduction and charge simulations.

    Example
    -------
    >>> import tidy3d as td
    >>> solid = td.ChargeConductorMedium(conductivity=3)

    Note
    ----
        The relative permittivity defaults to 1.

        In a charge simulation a conductor is an ideal equipotential electrode with no Joule
        heat of its own. On the accelerated solver, the contact faces of one conductor structure
        form one terminal, and a conductor without a boundary condition that touches the metal
        of a terminal joins it. A conductor that touches a semiconductor needs a
        :class:`.VoltageBC`, :class:`.CurrentBC` or :class:`.InsulatingBC`. A conductor that
        reaches only insulators and has no boundary condition floats with zero net charge. On
        the legacy solver, selected with ``use_accelerated_solver=False``, the faces of a
        conductor without a boundary condition carry no current.

        A self-heating charge simulation on the accelerated solver conducts heat through a
        conductor that has a solid heat medium. Other charge simulations leave conductors out
        of the heat solve, so a heat medium given to one is not used.
    """

    conductivity: PositiveFloat = Field(
        title="Electric conductivity",
        description="Electric conductivity of the material, used by conduction simulations. A "
        "charge simulation treats the conductor as an equipotential and does not use it.",
        json_schema_extra={"units": CONDUCTIVITY},
    )

    work_function: PositiveFloat | None = Field(
        default=None,
        title="Work function",
        description="Metal work function :math:`W` [eV]. Required on the metal of a Schottky "
        "contact and on the metal of a gate, a contact that reaches only insulators. A contact "
        "face on an insulator then sits at the potential :math:`V - (W - \\chi_\\mathrm{ref})` "
        "for an applied voltage :math:`V`, with :math:`\\chi_\\mathrm{ref}` the electron affinity "
        "of the reference semiconductor (see :class:`.VoltageBC`). This holds on every metal "
        "of a terminal, including the metal of an ohmic contact and metals of another medium "
        "that touch it, and then requires ``electron_affinity`` on the semiconductors. A metal "
        "of an ohmic contact without a work function, its own or one touching it, takes the "
        "potential of the contact's semiconductor faces on its insulator faces, as if its work "
        "function matched the semiconductor there. Used only by the accelerated solver.",
        json_schema_extra={"units": ELECTRON_VOLT},
    )


class SemiconductorMedium(AbstractChargeMedium):
    """
    Semiconductor medium for charge simulations.

    Notes
    -----
    A charge simulation solves the drift-diffusion equations in semiconductors:

    .. math::

        \\begin{equation}
                - \\nabla \\cdot \\left( \\varepsilon_0 \\varepsilon_r \\nabla \\psi \\right) = q
            \\left( p - n + N_d^+ - N_a^- \\right)
        \\end{equation}

    .. math::

        \\begin{equation}
            q \\frac{\\partial n}{\\partial t} = \\nabla \\cdot \\mathbf{J_n} - qR
        \\end{equation}

    .. math::

        \\begin{equation}
            q \\frac{\\partial p}{\\partial t} = -\\nabla \\cdot \\mathbf{J_p} - qR
        \\end{equation}

    The lattice temperature comes from the analysis: uniform with
    :class:`.IsothermalSteadyChargeDCAnalysis`, and prescribed or solved together with the
    charge transport with :class:`.SteadyChargeDCAnalysis`.

    The electron and hole current densities are

    .. math::

        \\begin{equation}
             \\mathbf{J_n} = q \\mu_n n \\mathbf{F_{n}} + q D_n \\nabla n
        \\end{equation}


    .. math::

        \\begin{equation}
             \\mathbf{J_p} = q \\mu_p p \\mathbf{F_{p}} - q D_p \\nabla p
        \\end{equation}


    with :math:`D_{n,p} = \\mu_{n,p} k_B T / q`. The effective fields :math:`\\mathbf{F_{n,p}}`
    [1]_ are the gradients of the carriers' driving potentials. Besides the electrostatic
    potential :math:`\\psi`, these include the electron affinity, the band gap and its narrowing
    :math:`\\Delta E_g`, the effective densities of states and, with Fermi-Dirac statistics, the
    degeneracy correction. Heterojunction band offsets, doping-dependent band-gap narrowing and,
    in non-isothermal simulations, lattice temperature gradients therefore all drive current.

    The symbols map to the fields of this class as follows.

     .. list-table::
       :widths: 25 25 75
       :header-rows: 1

       * - Symbol
         - Parameter Name
         - Description
       * - :math:`N_a`
         - ``N_a``
         - Acceptor concentration
       * - :math:`N_d`
         - ``N_d``
         - Donor concentration
       * - :math:`N_a^-`
         - ``acceptor_ionization``
         - Ionized acceptor concentration, :math:`N_a` unless the acceptors are incompletely
           ionized
       * - :math:`N_d^+`
         - ``donor_ionization``
         - Ionized donor concentration, :math:`N_d` unless the donors are incompletely
           ionized
       * - :math:`N_c`
         - ``N_c``
         - Effective density of states in the conduction band
       * - :math:`N_v`
         - ``N_v``
         - Effective density of states in the valence band
       * - :math:`R`
         - ``R``
         - Net recombination rate
       * - :math:`E_g`
         - ``E_g``
         - Band gap
       * - :math:`\\Delta E_g`
         - ``delta_E_g``
         - Band-gap narrowing
       * - :math:`\\chi`
         - ``electron_affinity``
         - Electron affinity
       * - :math:`\\mu_n`, :math:`\\mu_p`
         - ``mobility_n``, ``mobility_p``
         - Electron and hole mobilities
       * - :math:`\\varepsilon_r`
         - ``permittivity``
         - Relative permittivity
       * - :math:`q`
         - ``tidy3d.constants.Q_e``
         - Elementary charge

    Note
    ----
        An incomplete ionization law of ``donor_ionization`` or ``acceptor_ionization`` makes
        the dopant level exchange carriers with one band. Donors follow the electron quasi-Fermi
        level :math:`E_{Fn}` and acceptors the hole quasi-Fermi level :math:`E_{Fp}`. With
        Boltzmann statistics :math:`\\exp((E_{Fn} - E_c)/k_B T) = n/N_c`. With Fermi-Dirac
        statistics the exponent is the reduced Fermi level of the local carrier density. The
        occupation is the steady state of the level. In a small-signal analysis it follows the
        signal at every frequency, so the dopant charge responds as it does at low frequency.

        The ionized concentrations enter the Poisson equation and the charge neutrality of ohmic
        contacts. They also shift a :class:`SlotboomBandGapNarrowing`, so that neutral material
        keeps the minority-carrier density the narrowing was fitted to. Mobility, lifetime and
        band-gap narrowing models otherwise read the total doping.

    Example
    -------
        >>> import tidy3d as td
        >>> default_Si = td.SemiconductorMedium(
        ...     N_c=td.ConstantEffectiveDOS(N=2.86e19),
        ...     N_v=td.ConstantEffectiveDOS(N=3.1e19),
        ...     E_g=td.ConstantEnergyBandGap(eg=1.11),
        ...     mobility_n=td.CaugheyThomasMobility(
        ...         mu_min=52.2,
        ...         mu=1417.0,
        ...         ref_N=9.68e16,
        ...         exp_N=0.68,
        ...         exp_1=-0.57,
        ...         exp_2=-2.33,
        ...         exp_3=2.4,
        ...         exp_4=-0.146,
        ...     ),
        ...     mobility_p=td.CaugheyThomasMobility(
        ...         mu_min=44.9,
        ...         mu=470.5,
        ...         ref_N=2.23e17,
        ...         exp_N=0.719,
        ...         exp_1=-0.57,
        ...         exp_2=-2.23,
        ...         exp_3=2.4,
        ...         exp_4=-0.146,
        ...     ),
        ...     R=([
        ...         td.ShockleyReedHallRecombination(
        ...             tau_n=3.3e-6,
        ...             tau_p=4e-6
        ...         ),
        ...         td.RadiativeRecombination(
        ...             r_const=1.6e-14
        ...         ),
        ...         td.AugerRecombination(
        ...             c_n=2.8e-31,
        ...             c_p=9.9e-32
        ...         ),
        ...     ]),
        ...     delta_E_g=td.SlotboomBandGapNarrowing(
        ...         v1=6.92 * 1e-3,
        ...         n2=1.3e17,
        ...         c2=0.5,
        ...         min_N=1e15,
        ...     ),
        ...     N_a=[td.ConstantDoping(concentration=1e15)],
        ...     N_d=[td.ConstantDoping(concentration=1e15)]
        ... )


    Note
    ----
        - Carrier statistics are Boltzmann by default. For degenerate material, set
          ``fermi_dirac=True`` on the analysis.
        - The available analyses are steady-state DC and small-signal AC.
        - :math:`N_a` and :math:`N_d` each take one or more doping boxes. Boxes that overlap
          have their concentrations summed. Boxes that only share a boundary do not double the
          concentration there, and the box listed last takes precedence on that boundary. A
          :class:`.CustomDoping` adds a :class:`.SpatialDataArray` profile to the other boxes.

    References
    ----------
        .. [1] D. Schroeder, T. Ostermann, and O. Kalz, "Comparison of transport models for
               the simulation of degenerate semiconductors," Semicond. Sci. Technol. 9(4),
               364-369 (1994). DOI: 10.1088/0268-1242/9/4/005.
    """

    N_c: EffectiveDOSModelType | PositiveFloat = Field(
        title="Effective density of electron states",
        description="Effective density of states :math:`N_c` of the conduction band: a "
        ":class:`.ConstantEffectiveDOS`, :class:`.IsotropicEffectiveDOS`, "
        ":class:`.MultiValleyEffectiveDOS` or :class:`.DualValleyEffectiveDOS`. A float is "
        "deprecated and is converted to a :class:`.ConstantEffectiveDOS`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    N_v: EffectiveDOSModelType | PositiveFloat = Field(
        title="Effective density of hole states",
        description="Effective density of states :math:`N_v` of the valence band: a "
        ":class:`.ConstantEffectiveDOS`, :class:`.IsotropicEffectiveDOS`, "
        ":class:`.MultiValleyEffectiveDOS` or :class:`.DualValleyEffectiveDOS`. A float is "
        "deprecated and is converted to a :class:`.ConstantEffectiveDOS`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    E_g: EnergyBandGapModelType | PositiveFloat = Field(
        title="Band-gap energy",
        description="Band gap :math:`E_g`: a :class:`.ConstantEnergyBandGap` or "
        ":class:`.VarshniEnergyBandGap`. A float is deprecated and is converted to a "
        ":class:`.ConstantEnergyBandGap`.",
        json_schema_extra={"units": ELECTRON_VOLT},
    )

    electron_affinity: PositiveFloat | None = Field(
        default=None,
        title="Electron affinity",
        description="Electron affinity :math:`\\chi`. It sets the band offsets at "
        "heterojunctions and the barrier of a Schottky contact. It is required on the "
        "semiconductor of a Schottky contact, and on every semiconductor of a simulation with "
        "a gate, a contact that reaches only insulators. The accelerated solver reads an unset value as "
        "0 eV. The legacy solver ignores this field, uses 0 eV and warns.",
        json_schema_extra={"units": ELECTRON_VOLT},
    )

    richardson_electron: PositiveFloat | None = Field(
        default=None,
        title="Electron Richardson constant",
        description="Electron Richardson constant :math:`A^*_n` [A/(cm^2 K^2)]. It sets the "
        "thermionic emission velocity :math:`A^*_n T^2 / (q N_c)` of electrons at Schottky "
        "contacts and heterojunctions. It is required on the semiconductor of a Schottky "
        "contact. At a heterojunction both sides use the geometric mean of their two values, "
        "and an unset value defaults to :math:`A_0 m^*/m_0`, with "
        ":math:`A_0 = 120.17` A/(cm^2 K^2) and :math:`m^*` the density-of-states mass that "
        "``N_c`` gives at 300 K. The legacy solver ignores this field.",
    )

    richardson_hole: PositiveFloat | None = Field(
        default=None,
        title="Hole Richardson constant",
        description="Hole Richardson constant :math:`A^*_p` [A/(cm^2 K^2)]. It sets the "
        "thermionic emission velocity :math:`A^*_p T^2 / (q N_v)` of holes at Schottky "
        "contacts and heterojunctions. It is required on the semiconductor of a Schottky "
        "contact. At a heterojunction both sides use the geometric mean of their two values, "
        "and an unset value defaults to :math:`A_0 m^*/m_0`, with "
        ":math:`A_0 = 120.17` A/(cm^2 K^2) and :math:`m^*` the density-of-states mass that "
        "``N_v`` gives at 300 K. The legacy solver ignores this field.",
    )

    mobility_n: MobilityModelType = Field(
        discriminator=TYPE_TAG_STR,
        title="Mobility model for electrons",
        description="Electron mobility model: a :class:`.ConstantMobilityModel`, "
        ":class:`.CaugheyThomasMobility`, :class:`.MasettiMobility` or "
        ":class:`.AlloyMobility`, of the same class as ``mobility_p``.",
    )

    mobility_p: MobilityModelType = Field(
        discriminator=TYPE_TAG_STR,
        title="Mobility model for holes",
        description="Hole mobility model: a :class:`.ConstantMobilityModel`, "
        ":class:`.CaugheyThomasMobility`, :class:`.MasettiMobility` or "
        ":class:`.AlloyMobility`, of the same class as ``mobility_n``.",
    )

    R: tuple[discriminated_union(RecombinationModelType), ...] = Field(
        default=(),
        title="Generation-Recombination models",
        description="Generation and recombination models of the medium. Each mechanism, such "
        "as Shockley-Read-Hall, Auger, radiative, band-to-band tunneling or impact ionization, "
        "may appear at most once. Of a mechanism listed twice, only one entry is used, and the "
        "medium warns. On the accelerated solver several :class:`.DistributedGeneration` entries "
        "add up. The legacy solver uses only the last one.",
    )

    delta_E_g: BandGapNarrowingModelType | None = Field(
        default=None,
        title="Band-gap narrowing model.",
        description="Band-gap narrowing model :math:`\\Delta E_g`, a "
        ":class:`.SlotboomBandGapNarrowing`. ``None`` means no narrowing.",
        json_schema_extra={"units": ELECTRON_VOLT},
    )

    N_a: (
        tuple[discriminated_union(DopingBoxType), ...]
        | list[discriminated_union(DopingBoxType)]
        | SpatialDataArray
        | NonNegativeFloat
    ) = Field(
        default=(),
        title="Doping: Acceptor concentration",
        description="Acceptor concentration :math:`N_a`: a tuple of doping boxes, such as "
        ":class:`.ConstantDoping`, :class:`.GaussianDoping` and :class:`.CustomDoping`, or a "
        ":class:`.SpatialDataArray`. A float is deprecated and is converted to a "
        ":class:`.ConstantDoping`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    N_d: (
        tuple[discriminated_union(DopingBoxType), ...]
        | list[discriminated_union(DopingBoxType)]
        | SpatialDataArray
        | NonNegativeFloat
    ) = Field(
        default=(),
        title="Doping: Donor concentration",
        description="Donor concentration :math:`N_d`: a tuple of doping boxes, such as "
        ":class:`.ConstantDoping`, :class:`.GaussianDoping` and :class:`.CustomDoping`, or a "
        ":class:`.SpatialDataArray`. A float is deprecated and is converted to a "
        ":class:`.ConstantDoping`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    donor_ionization: DopantIonizationModelType | None = Field(
        default=None,
        discriminator=TYPE_TAG_STR,
        title="Donor ionization",
        description="Incomplete ionization law of the donors, which gives the ionized donor "
        "concentration :math:`N_d^+` from the electron quasi-Fermi level: a "
        ":class:`.PearsonBardeenIonization`, :class:`.AltermattSchenkIonization` or "
        ":class:`.MultiSiteIonization`. ``None`` means full ionization. It is supported only by "
        "the accelerated solver.",
    )

    acceptor_ionization: DopantIonizationModelType | None = Field(
        default=None,
        discriminator=TYPE_TAG_STR,
        title="Acceptor ionization",
        description="Incomplete ionization law of the acceptors, which gives the ionized acceptor "
        "concentration :math:`N_a^-` from the hole quasi-Fermi level: a "
        ":class:`.PearsonBardeenIonization`, :class:`.AltermattSchenkIonization` or "
        ":class:`.MultiSiteIonization`. ``None`` means full ionization. It is supported only by "
        "the accelerated solver.",
    )

    @field_validator("R")
    @classmethod
    def _warn_one_model_per_mechanism(
        cls, val: tuple[RecombinationModelType, ...]
    ) -> tuple[RecombinationModelType, ...]:
        """Warn about a mechanism listed twice: the solver keeps one model per mechanism."""
        # Thin check over the core rule, for two named reasons. Built at import: the material
        # library builds this class during `import tidy3d`, so the construction path would load
        # the moved schema at import. Warning: the class holds data arrays, so a rerun at a
        # parent's location would log the warning again.
        from flexcompute.tcad.schema.validation_schema import (
            RecombinationModelsInput,
        )
        from flexcompute.tcad.validation import (
            validate_repeated_recombination_mechanism,
        )

        models = RecombinationModelsInput(model_names=tuple(type(model).__name__ for model in val))
        for diagnostic in validate_repeated_recombination_mechanism(models):
            log.warning(diagnostic.message)
        return val

    # DEPRECATION VALIDATORS
    @field_validator("N_c")
    @classmethod
    @always_validate
    def check_nc_uses_model(cls, val: EffectiveDOSModelType | float) -> EffectiveDOSModelType:
        """Issue deprecation warning if float is provided"""
        if isinstance(val, (float, int)):
            log.warning(
                "Passing a float to 'N_c' is deprecated and will be removed in future versions. "
                "Please use 'ConstantEffectiveDOS' instead."
            )
            return ConstantEffectiveDOS(N=val)
        return val

    @field_validator("N_v")
    @classmethod
    @always_validate
    def check_nv_uses_model(cls, val: EffectiveDOSModelType | float) -> EffectiveDOSModelType:
        """Issue deprecation warning if float is provided"""
        if isinstance(val, (float, int)):
            log.warning(
                "Passing a float to 'N_v' is deprecated and will be removed in future versions. "
                "Please use 'ConstantEffectiveDOS' instead."
            )
            return ConstantEffectiveDOS(N=val)
        return val

    @field_validator("E_g")
    @classmethod
    @always_validate
    def check_eg_uses_model(cls, val: EnergyBandGapModelType | float) -> EnergyBandGapModelType:
        """Issue deprecation warning if float is provided"""
        if isinstance(val, (float, int)):
            log.warning(
                "Passing a float to 'E_g' is deprecated and will be removed in future versions. "
                "Please use 'ConstantEnergyBandGap' instead."
            )
            return ConstantEnergyBandGap(eg=val)
        return val

    @field_validator("N_d")
    @classmethod
    @always_validate
    def check_nd_uses_model(
        cls,
        val: NonNegativeFloat | SpatialDataArray | tuple[DopingBoxType, ...] | list[DopingBoxType],
    ) -> SpatialDataArray | tuple[DopingBoxType, ...]:
        """Issue deprecation warning if float is provided"""
        if isinstance(val, list):
            return tuple(val)
        if isinstance(val, (float, int)):
            log.warning(
                "Passing a float to 'N_d' is deprecated and will be removed in future versions. "
                f"Please use a list of 'DopingBoxType' instead, e.g., [ConstantDoping(concentration={val})]."
            )
            return (ConstantDoping(concentration=val),)
        return val

    @field_validator("N_a")
    @classmethod
    @always_validate
    def check_na_uses_model(
        cls,
        val: NonNegativeFloat | SpatialDataArray | tuple[DopingBoxType, ...] | list[DopingBoxType],
    ) -> SpatialDataArray | tuple[DopingBoxType, ...]:
        """Issue deprecation warning if float is provided"""
        if isinstance(val, list):
            return tuple(val)
        if isinstance(val, (float, int)):
            log.warning(
                "Passing a float to 'N_a' is deprecated and will be removed in future versions. "
                f"Please use a list of 'DopingBoxType' instead, e.g., [ConstantDoping(concentration={val})]."
            )
            return (ConstantDoping(concentration=val),)
        return val

    @model_validator(mode="after")
    def _run_after_validators(self) -> Self:
        """Run post-init validations in an explicit, dependency-aware order."""
        self._check_alloy_mole_fractions_match()
        self._check_ionization_energies_below_band_gap()
        return self

    def _check_alloy_mole_fractions_match(self) -> Self:
        """Electrons and holes of one medium see the same alloy composition."""
        # Thin check over the core rule, for the named reason built at import: the material
        # library builds this class during `import tidy3d`, so the construction path would load
        # the moved schema at import.
        from flexcompute.tcad.schema.validation_schema import (
            AlloyMoleFractionsInput,
        )
        from flexcompute.tcad.validation import validate_alloy_mole_fractions

        from tidy3d.em.translate.components import _present

        electrons, holes = self.mobility_n, self.mobility_p
        fractions = AlloyMoleFractionsInput(
            mole_fraction_n=electrons.mole_fraction
            if isinstance(electrons, AlloyMobility)
            else None,
            mole_fraction_p=holes.mole_fraction if isinstance(holes, AlloyMobility) else None,
        )
        _present(self, validate_alloy_mole_fractions(fractions))
        return self

    def _check_ionization_energies_below_band_gap(self) -> Self:
        """Every ionization energy lies below the largest band gap of the medium."""
        # Thin check over the core rule, for the named reason built at import: the material
        # library builds this class during `import tidy3d`, so the construction path would load
        # the moved schema at import.
        from flexcompute.tcad.schema.validation_schema import (
            IonizationLevelInput,
            IonizationLevelsInput,
        )
        from flexcompute.tcad.validation import validate_ionization_energies

        from tidy3d.em.translate.components import _present

        levels = []
        for field, law in (
            ("donor_ionization", self.donor_ionization),
            ("acceptor_ionization", self.acceptor_ionization),
        ):
            if law is None:
                continue
            if isinstance(law, MultiSiteIonization):
                levels += [
                    IonizationLevelInput(field=field, energy=site.level.energy, site=k)
                    for k, site in enumerate(law.sites)
                ]
            else:
                levels.append(IonizationLevelInput(field=field, energy=law.energy))
        gap = self.E_g.eg if isinstance(self.E_g, ConstantEnergyBandGap) else self.E_g.eg_0
        inputs = IonizationLevelsInput(largest_band_gap=gap, levels=levels)
        _present(self, validate_ionization_energies(inputs))
        return self
