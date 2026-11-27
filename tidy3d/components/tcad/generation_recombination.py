from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.data.data_array import SpatialDataArray
from tidy3d.constants import PERCMCUBE, SECOND


class FossumCarrierLifetime(Tidy3dBaseModel):
    """
    Doping- and temperature-dependent Shockley-Read-Hall lifetime after Fossum and Lee.

    Notes
    -----

        The lifetime depends on the lattice temperature :math:`T` and the total doping
        :math:`N = N_d + N_a`:

        .. math::

            \\tau(N, T) = \\frac{\\tau_{300}\\,(T/300\\,\\text{K})^{\\alpha_T}}{A + B\\,(N/N_0) + C\\,(N/N_0)^{\\alpha}}

        :math:`N` is the total doping, also where the medium sets incomplete ionization.
        ``A=1``, ``B=1`` and ``C=0`` give the doping dependence :math:`1/(1 + N/N_0)` of
        Fossum and Lee [1]_. With :math:`\\alpha = 2` the :math:`C` term gives the
        :math:`1/N^2` decrease of the lifetime at high doping that Roulston et al. [2]_
        describe, which includes Auger recombination. The temperature factor follows
        Klaassen [3]_. A value of ``A`` other than 1 warns.

    Example
    -------
        >>> import tidy3d as td
        >>> lifetime = td.FossumCarrierLifetime(
        ...     tau_300=3.3e-6, alpha_T=-0.5, N0=7.1e15, A=1, B=0, C=1, alpha=1
        ... )

    References
    ----------

        .. [1] J. G. Fossum and D. S. Lee, "A physical model for the dependence of carrier
               lifetime on doping density in nondegenerate silicon," Solid-State Electronics
               25(8), 741-747 (1982). DOI: 10.1016/0038-1101(82)90203-9.

        .. [2] D. J. Roulston, N. D. Arora, and S. G. Chamberlain, "Modeling and measurement
               of minority-carrier lifetime versus doping in diffused layers of n+-p silicon
               diodes," IEEE Transactions on Electron Devices 29(2), 284-291 (1982).
               DOI: 10.1109/T-ED.1982.20697.

        .. [3] D. B. M. Klaassen, "A unified mobility model for device simulation. II.
               Temperature dependence of carrier mobility and lifetime," Solid-State
               Electronics 35(7), 961-967 (1992). DOI: 10.1016/0038-1101(92)90326-8.

    """

    tau_300: PositiveFloat = Field(
        title="Lifetime at 300 K",
        description="Lifetime :math:`\\tau_{300}` at 300 K.",
        json_schema_extra={"units": SECOND},
    )

    alpha_T: float = Field(
        title="Temperature exponent",
        description="Exponent :math:`\\alpha_T` of the temperature factor.",
    )

    N0: PositiveFloat = Field(
        title="Reference doping",
        description="Reference doping :math:`N_0`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    A: float = Field(
        title="Constant A",
        description="Constant term :math:`A` of the denominator. Values other than 1 warn.",
    )

    B: float = Field(
        title="Constant B",
        description="Coefficient :math:`B` of the linear doping term.",
    )

    C: float = Field(
        title="Constant C",
        description="Coefficient :math:`C` of the power-law doping term.",
    )

    alpha: float = Field(
        title="Exponent constant",
        description="Exponent :math:`\\alpha` of the power-law doping term.",
    )


class PalankovskiQuayApproxCarrierLifetime(Tidy3dBaseModel):
    """
    Doping- and temperature-dependent Shockley-Read-Hall lifetime after Palankovski and Quay.

    Notes
    -----

        The lifetime depends on the lattice temperature :math:`T` and the total doping
        :math:`N = N_d + N_a`:

        .. math::

            \\tau(N, T) = \\tau_{max} \\left(\\frac{\\max(N, N_{ref})}{N_{ref}}\\right)^{-\\gamma}
            \\left(\\frac{T}{300\\,\\text{K}}\\right)^{\\alpha_T}

        Up to :math:`N_{ref}` the lifetime at 300 K is :math:`\\tau_{max}`. :math:`N` is the
        total doping, also where the medium sets incomplete ionization. This is the doping
        dependence of Eqs. (3.157) and (3.158) of Palankovski and Quay [1]_ with the
        temperature factor of their Eqs. (3.160) and (3.161), which fix
        :math:`\\alpha_T = -3/2`. Their Table 3.38 gives parameter values for Si, SiGe, GaAs,
        InGaAs and InAlAs. The tunneling enhancement of their Eqs. (3.160) and (3.161) is not
        part of this model. Trap-assisted tunneling is set with the ``field_enhancement`` of
        :class:`ShockleyReedHallRecombination`.

    Note
    ----
    The model is supported only by the accelerated solver.

    Example
    -------
        Silicon electrons, from Table 3.38 of [1]_:

        >>> import tidy3d as td
        >>> tau_n_si = td.PalankovskiQuayApproxCarrierLifetime(
        ...     tau_max=1e-5, N_ref=1e16, gamma=1.0, alpha_T=-1.5
        ... )

    References
    ----------

        .. [1] V. Palankovski and R. Quay, Analysis and Simulation of Heterostructure Devices,
               Springer, Vienna (2004). DOI: 10.1007/978-3-7091-0560-3.

    """

    tau_max: PositiveFloat = Field(
        title="Reference lifetime",
        description="Lifetime :math:`\\tau_{max}` at 300 K and a total doping up to "
        ":math:`N_{ref}`.",
        json_schema_extra={"units": SECOND},
    )

    N_ref: PositiveFloat = Field(
        title="Reference doping concentration",
        description="Reference doping :math:`N_{ref}`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    gamma: float = Field(
        default=1.0,
        title="Doping exponent",
        description="Exponent :math:`\\gamma` of the doping dependence.",
    )

    alpha_T: float = Field(
        default=-1.5,
        title="Temperature exponent",
        description="Exponent :math:`\\alpha_T` of the temperature factor. The default is the "
        "value of Palankovski and Quay.",
    )


CarrierLifetimeType = FossumCarrierLifetime | PalankovskiQuayApproxCarrierLifetime


class AugerRecombination(Tidy3dBaseModel):
    """
    Auger recombination.

    Notes
    -----

        .. math::

            R_{Auger} = \\left( C_n n + C_p p \\right) \\left( n p - n_{i,\\mathrm{eff}}^2 \\right)

        where :math:`n_{i,\\mathrm{eff}}` is the effective intrinsic density defined in
        :class:`ShockleyReedHallRecombination`. The coefficients :math:`C_n` and :math:`C_p` do
        not depend on temperature or doping.

    Example
    -------
        Silicon values of Dziewior and Schmid [1]_:

        >>> import tidy3d as td
        >>> auger_si = td.AugerRecombination(c_n=2.8e-31, c_p=9.9e-32)

    References
    ----------

        .. [1] J. Dziewior and W. Schmid, "Auger coefficients for highly doped and highly
               excited silicon," Applied Physics Letters 31(5), 346-348 (1977).
               DOI: 10.1063/1.89694.
    """

    c_n: PositiveFloat = Field(
        title="Constant for electrons",
        description="Auger coefficient :math:`C_n` of electrons.",
        json_schema_extra={"units": "cm^6/s"},
    )

    c_p: PositiveFloat = Field(
        title="Constant for holes",
        description="Auger coefficient :math:`C_p` of holes.",
        json_schema_extra={"units": "cm^6/s"},
    )


class RadiativeRecombination(Tidy3dBaseModel):
    """
    Radiative recombination.

    Notes
    -----

        .. math::

            R_{rad} = C \\left( n p - n_{i,\\mathrm{eff}}^2 \\right)

        where :math:`C` is ``r_const`` and :math:`n_{i,\\mathrm{eff}}` is the effective
        intrinsic density defined in :class:`ShockleyReedHallRecombination`. :math:`C` does not
        depend on temperature or carrier density.

    Example
    -------
        >>> import tidy3d as td
        >>> radiative = td.RadiativeRecombination(r_const=1.6e-14)
    """

    r_const: float = Field(
        title="Radiation constant",
        description="Radiative recombination coefficient :math:`C`.",
        json_schema_extra={"units": "cm^3/s"},
    )


class HurkxTrapAssistedTunneling(Tidy3dBaseModel):
    """
    Trap-assisted tunneling enhancement of Shockley-Read-Hall recombination after Hurkx et al.

    Notes
    -----

        As the ``field_enhancement`` of :class:`ShockleyReedHallRecombination`, the model
        divides each lifetime by :math:`1 + \\Gamma_c`, for the carriers :math:`c = n, p`. As
        the ``field_enhancement`` of :class:`SurfaceShockleyReedHallRecombination`, it
        multiplies each surface recombination velocity by :math:`1 + \\Gamma_c`. The trap-level
        densities :math:`n_1` and :math:`p_1` do not change, so the rate still vanishes in
        equilibrium.

        The enhancement factor is the field-effect function of Hurkx et al. [1]_

        .. math::

            \\Gamma_c = \\int_0^{\\Delta_c}
                \\exp \\left[ w - \\frac{2}{3} \\frac{E_{0,c}}{|\\mathbf{E}|} w^{3/2} \\right] dw,
            \\qquad
            E_{0,c} = \\frac{\\sqrt{8 \\, m_{t,c} \\, m_0 \\, (k_B T)^3}}{q \\hbar},

        where :math:`|\\mathbf{E}|` is the local electric field and :math:`T` the lattice
        temperature. The upper limit, in units of :math:`k_B T` and zero if negative, is the
        smaller of the energy between the trap level and the carrier's band edge and the energy
        between that band edge and the carrier's quasi-Fermi level [1]_:

        .. math::

            \\Delta_n = \\min \\left[ \\frac{E_c - E_T}{k_B T}, -\\eta_n \\right], \\qquad
            \\Delta_p = \\min \\left[ \\frac{E_T - E_v}{k_B T}, -\\eta_p \\right].

        The reduced quasi-Fermi levels are :math:`\\eta_n = \\ln(n/N_c)` and
        :math:`\\eta_p = \\ln(p/N_v)` with Boltzmann statistics, and
        :math:`F_{1/2}^{-1}(n/N_c)` and :math:`F_{1/2}^{-1}(p/N_v)` with Fermi-Dirac statistics.
        The trap level :math:`E_T` lies at the intrinsic level in the bulk and ``E_t`` above it
        on a surface:

        .. math::

            E_c - E_T = \\frac{E_g - \\Delta E_g}{2} - \\frac{k_B T}{2} \\ln \\frac{N_v}{N_c} - E_t,
            \\qquad
            E_T - E_v = \\frac{E_g - \\Delta E_g}{2} + \\frac{k_B T}{2} \\ln \\frac{N_v}{N_c} + E_t,

        with :math:`E_t = 0` in the bulk.

        The tunneling masses :math:`m_{t,n}` and :math:`m_{t,p}` are single-carrier masses, not
        the reduced mass of band-to-band tunneling. The defaults are the germanium conductivity
        mass of electrons and light-hole mass [2]_. Hurkx et al. found :math:`0.25\\,m_0` for
        silicon [1]_. A mass below :math:`10^{-3}\\,m_0` warns, since it usually means a value
        given in kilograms.

        A :class:`SurfaceShockleyReedHallRecombination` with a ``field_enhancement`` cannot
        share its placement with a :class:`.VoltageBC` or a :class:`.CurrentBC`.

    Note
    ----
    The model is supported only by the accelerated solver.

    Example
    -------
        >>> import tidy3d as td
        >>> tat = td.HurkxTrapAssistedTunneling(m_t_n=0.12, m_t_p=0.043)
        >>> srh = td.ShockleyReedHallRecombination(
        ...     tau_n=1e-9,
        ...     tau_p=1e-9,
        ...     field_enhancement=tat,
        ... )

    References
    ----------
        .. [1] G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers, "A new recombination
               model for device simulation including tunneling," IEEE Transactions on Electron
               Devices 39(2), 331-338 (1992). DOI: 10.1109/16.121690.
        .. [2] Ioffe Institute, "Band structure and carrier concentration of Germanium (Ge),"
               NSM Archive, http://www.ioffe.ru/SVA/NSM/Semicond/Ge/bandstr.html.
    """

    m_t_n: PositiveFloat = Field(
        default=0.12,
        title="Electron tunneling effective mass",
        description="Electron tunneling mass :math:`m_{t,n}` in units of the free electron "
        "mass :math:`m_0`. The default is the conductivity mass of germanium electrons.",
        json_schema_extra={"units": "m_0"},
    )

    m_t_p: PositiveFloat = Field(
        default=0.043,
        title="Hole tunneling effective mass",
        description="Hole tunneling mass :math:`m_{t,p}` in units of the free electron mass "
        ":math:`m_0`. The default is the light-hole mass of germanium.",
        json_schema_extra={"units": "m_0"},
    )


class ShockleyReedHallRecombination(Tidy3dBaseModel):
    """Shockley-Read-Hall recombination through traps at the intrinsic level.

    Notes
    -----

        The rate of Shockley and Read [1]_ and Hall [2]_ is

        .. math::

           R_{SRH} = \\frac{n p - n_{i,\\mathrm{eff}}^2}{\\tau_p \\left(n + n_{i,\\mathrm{eff}}\\right) + \\tau_n \\left(p + n_{i,\\mathrm{eff}}\\right)}

        with the effective intrinsic density

        .. math::

           n_{i,\\mathrm{eff}}^2 = \\gamma_n \\gamma_p N_c N_v \\exp\\left(-\\frac{E_g - \\Delta E_g}{k_B T}\\right),

        which includes the band-gap narrowing :math:`\\Delta E_g` and, with Fermi-Dirac
        statistics, the degeneracy factors :math:`\\gamma_n` and :math:`\\gamma_p`. Both factors
        are 1 with Boltzmann statistics. The lifetimes :math:`\\tau_n` and :math:`\\tau_p` are
        constants or :class:`FossumCarrierLifetime` or
        :class:`PalankovskiQuayApproxCarrierLifetime` models. ``field_enhancement`` shortens
        both lifetimes in high fields by trap-assisted tunneling.

    Note
    ----
    ``PalankovskiQuayApproxCarrierLifetime`` lifetimes and ``field_enhancement`` are supported
    only by the accelerated solver.

    Example
    -------
        >>> import tidy3d as td
        >>> srh = td.ShockleyReedHallRecombination(tau_n=3.3e-6, tau_p=4e-6)

    References
    ----------

        .. [1] W. Shockley and W. T. Read, "Statistics of the recombinations of holes and
               electrons," Physical Review 87(5), 835-842 (1952). DOI: 10.1103/PhysRev.87.835.

        .. [2] R. N. Hall, "Electron-hole recombination in germanium," Physical Review 87(2),
               387 (1952). DOI: 10.1103/PhysRev.87.387.
    """

    tau_n: PositiveFloat | CarrierLifetimeType = Field(
        title="Electron lifetime",
        description="Electron lifetime :math:`\\tau_n`, a constant or a lifetime model.",
        json_schema_extra={"units": SECOND},
    )

    tau_p: PositiveFloat | CarrierLifetimeType = Field(
        title="Hole lifetime",
        description="Hole lifetime :math:`\\tau_p`, a constant or a lifetime model.",
        json_schema_extra={"units": SECOND},
    )

    field_enhancement: HurkxTrapAssistedTunneling | None = Field(
        default=None,
        title="Trap-assisted tunneling field enhancement",
        description="Trap-assisted tunneling enhancement, which divides both lifetimes by "
        ":math:`1 + \\Gamma`, with :math:`\\Gamma` evaluated per carrier from the local "
        "electric field. ``None`` gives the unenhanced rate. It is supported only by the "
        "accelerated solver.",
    )


class DistributedGeneration(Tidy3dBaseModel):
    """Spatially varying generation rate.

    Notes
    -----
    The rate :math:`G` is added to both continuity equations. It is interpolated onto the mesh
    and is zero outside the coordinates of ``rate``. ``rate`` must have more than one coordinate
    along at least two axes. Along an axis with a single coordinate the rate is uniform. On the
    accelerated solver several entries in a medium's ``R`` add up. The legacy solver uses only
    the last one.

    Example
    -------
    >>> import tidy3d as td
    >>> import numpy as np
    >>> x = [1,2]
    >>> y = [2,3,4]
    >>> z = [3,4,5,6]
    >>> coords = dict(x=x, y=y, z=z)
    >>> fd = td.SpatialDataArray(np.random.random((2,3,4)), coords=coords)
    >>> dist_g = td.DistributedGeneration(rate=fd)
    """

    rate: SpatialDataArray = Field(
        title="Generation rate",
        description="Generation rate :math:`G`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    @classmethod
    def from_rate_um3(cls, gen_um3: SpatialDataArray) -> DistributedGeneration:
        """Creates a DistributedGeneration from a SpatialDataArray in um^-3 s^-1."""
        gen_cm3 = np.array(gen_um3.data) * 1e12  # Convert from um^-3 to cm^-3
        new_gen = SpatialDataArray(gen_cm3, coords=gen_um3.coords)
        return cls(rate=new_gen)


class HurkxDirectBandToBandTunneling(Tidy3dBaseModel):
    """
    Direct band-to-band tunneling after Hurkx et al.

    Notes
    -----

    .. math::

        R_{BTBT} = A \\, \\frac{n p - n_{i,\\mathrm{eff}}^2}{(n + n_{i,\\mathrm{eff}})(p + n_{i,\\mathrm{eff}})}
        \\left( \\frac{|\\mathbf{E}|}{E_0} \\right)^{\\sigma}
        \\exp \\left[ -\\frac{B}{|\\mathbf{E}|}
        \\left( \\frac{E_g(T) - \\Delta E_g}{E_g(300\\,\\text{K})} \\right)^{3/2} \\right]

    where :math:`|\\mathbf{E}|` is the local electric field, :math:`E_g(T)` the band gap at the
    lattice temperature, :math:`\\Delta E_g` the band-gap narrowing, :math:`E_g(300\\,\\text{K})`
    the band gap at 300 K without narrowing, and :math:`n_{i,\\mathrm{eff}}` the effective
    intrinsic density defined in :class:`ShockleyReedHallRecombination`. The rate is negative,
    that is generation, where :math:`n p < n_{i,\\mathrm{eff}}^2`.

    This is Eq. (3.186) of Palankovski and Quay [1]_, after Hurkx et al. [2]_, whose :math:`B`
    and :math:`F_0` are :math:`A` and :math:`B` here. The defaults are the values of [1]_,
    p. 125. Its :math:`B = 1.9 \\times 10^{6}` V/cm is ten times smaller than the silicon value
    :math:`1.9 \\times 10^{7}` V/cm of [2]_.

    Example
    -------
    Silicon values of Hurkx et al. [2]_:

    >>> import tidy3d as td
    >>> btbt_si = td.HurkxDirectBandToBandTunneling(A=4e14, B=1.9e7, E_0=1, sigma=2.5)

    References
    ----------
        .. [1] V. Palankovski and R. Quay, Analysis and Simulation of Heterostructure Devices,
               Springer, Vienna (2004). DOI: 10.1007/978-3-7091-0560-3.
        .. [2] G. A. M. Hurkx, D. B. M. Klaassen, and M. P. G. Knuvers, "A new recombination
               model for device simulation including tunneling," IEEE Transactions on Electron
               Devices 39(2), 331-338 (1992). DOI: 10.1109/16.121690.
    """

    A: PositiveFloat = Field(
        default=4e14,
        title="Parameter :math:`A`",
        description="Prefactor :math:`A`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )
    B: float = Field(
        default=1.9e6,
        title="Parameter :math:`B`",
        description="Field parameter :math:`B`. The default is the value of Palankovski and "
        "Quay, ten times smaller than the silicon value 1.9e7 V/cm of Hurkx et al.",
        json_schema_extra={"units": "V/cm"},
    )
    E_0: PositiveFloat = Field(
        default=1,
        title="Reference electric field :math:`E_0`",
        description="Reference field :math:`E_0`.",
        json_schema_extra={"units": "V/cm"},
    )
    sigma: float = Field(
        default=2.5,
        title="Exponent parameter",
        description="Field exponent :math:`\\sigma`. Palankovski and Quay use 2.5 for indirect "
        "and 2 for direct semiconductors.",
    )


class SurfaceShockleyReedHallRecombination(Tidy3dBaseModel):
    """
    Surface Shockley-Read-Hall (SRH) recombination at a single trap level.

    Notes
    -----

        The SRH rate [1]_ [2]_ of a single interface trap level, per unit area [3]_:

        .. math::

           R_s = \\frac{n p - n_{i,\\mathrm{eff}}^2}
                       {(n + n_1)/S_p + (p + p_1)/S_n}

        with :math:`n_1 = n_{i,\\mathrm{eff}}\\,e^{(E_t - E_F^i)/k_B T}` and
        :math:`p_1 = n_{i,\\mathrm{eff}}\\,e^{(E_F^i - E_t)/k_B T}`, where ``E_t`` is the trap
        level relative to the intrinsic Fermi level :math:`E_F^i`. The default ``E_t = 0`` is a
        mid-gap trap, for which :math:`n_1 = p_1 = n_{i,\\mathrm{eff}}`.

        As in [4]_, the same :math:`n_{i,\\mathrm{eff}}`, the effective intrinsic density
        defined in :class:`ShockleyReedHallRecombination`, enters the numerator and
        :math:`n_1`, :math:`p_1`.

        Use this model in a :class:`.SurfaceRecombinationBC` on a free surface, a
        semiconductor/insulator interface, a junction between regions of the same material, or
        an ohmic contact. A heterojunction takes
        :class:`HeterojunctionSurfaceShockleyReedHallRecombination` instead.

        Typical values for crystalline silicon are listed below.

        * Annealed Al2O3, SiNx or thermal SiO2 on undiffused silicon of about 1 ohm cm: about
          1 to 10 cm/s, and below 1 cm/s for the best films [5]_ [6]_. These are effective
          values that include the field effect of the charge in the film, so a ``Q_f`` for the
          same film counts that charge twice.
        * The same films before annealing, or oxides made at low temperature: about 10 to
          1000 cm/s [5]_ [6]_.
        * Bare silicon on a heavily doped n-type surface: about :math:`2 \\times 10^5` cm/s [7]_.
        * Metal on a heavily doped n-type surface: about :math:`3 \\times 10^6` cm/s [7]_.

    Note
    ----
    The model is supported only by the accelerated solver.

    Example
    -------
        >>> import tidy3d as td
        >>> # Mid-gap traps (default)
        >>> sr = td.SurfaceShockleyReedHallRecombination(S_n=1e3, S_p=1e3)
        >>> # Trap level 0.05 eV above the intrinsic Fermi level
        >>> sr = td.SurfaceShockleyReedHallRecombination(S_n=1e3, S_p=1e3, E_t=0.05)

    References
    ----------
        .. [1] W. Shockley and W. T. Read, "Statistics of the recombinations of holes and
               electrons," Phys. Rev. 87(5), 835-842 (1952). DOI: 10.1103/PhysRev.87.835.
        .. [2] R. N. Hall, "Electron-hole recombination in germanium," Phys. Rev. 87(2), 387
               (1952). DOI: 10.1103/PhysRev.87.387.
        .. [3] D. J. Fitzgerald and A. S. Grove, "Surface recombination in semiconductors,"
               Surf. Sci. 9(2), 347-369 (1968). DOI: 10.1016/0039-6028(68)90182-9.
        .. [4] P. P. Altermatt, "Models for numerical device simulations of crystalline
               silicon solar cells: a review," J. Comput. Electron. 10(3), 314-330 (2011).
               DOI: 10.1007/s10825-011-0367-6.
        .. [5] R. S. Bonilla, B. Hoex, P. Hamer, and P. R. Wilshaw, "Dielectric surface
               passivation for silicon solar cells: a review," Phys. Status Solidi A 214(7),
               1700293 (2017). DOI: 10.1002/pssa.201700293.
        .. [6] G. Dingemans and W. M. M. Kessels, "Status and prospects of Al2O3-based surface
               passivation schemes for silicon solar cells," J. Vac. Sci. Technol. A 30(4),
               040802 (2012). DOI: 10.1116/1.4728205.
        .. [7] A. Cuevas, P. A. Basore, G. Giroult-Matlakowski, and C. Dubois, "Surface
               recombination velocity of highly doped n-type silicon," J. Appl. Phys. 80(6),
               3370-3375 (1996). DOI: 10.1063/1.363250.
    """

    S_n: NonNegativeFloat = Field(
        title="Electron surface recombination velocity",
        description="Electron surface recombination velocity :math:`S_n`. Zero means no "
        "electron capture.",
        json_schema_extra={"units": "cm/s"},
    )
    S_p: NonNegativeFloat = Field(
        title="Hole surface recombination velocity",
        description="Hole surface recombination velocity :math:`S_p`. Zero means no hole capture.",
        json_schema_extra={"units": "cm/s"},
    )
    E_t: float = Field(
        default=0.0,
        title="Trap level relative to intrinsic Fermi",
        description="Energy of the interface trap level relative to the intrinsic Fermi "
        "level. ``0`` is mid-gap, and positive values lie above it. A value outside "
        "-1.5 eV to 1.5 eV draws a warning.",
        json_schema_extra={"units": "eV"},
    )
    field_enhancement: HurkxTrapAssistedTunneling | None = Field(
        default=None,
        title="Trap-assisted tunneling field enhancement",
        description="Optional :class:`HurkxTrapAssistedTunneling` model, which multiplies "
        "each surface recombination velocity by :math:`1 + \\Gamma`, with :math:`\\Gamma` "
        "evaluated per carrier from the local electric field. It is not allowed on a "
        "placement shared with a :class:`.VoltageBC` or :class:`.CurrentBC`.",
    )


class HeterojunctionCaptureSide(Tidy3dBaseModel):
    """
    One side of a heterojunction interface trap, given by the structure or medium the trap
    captures carriers from and the capture velocities from that side.

    Example
    -------
        >>> import tidy3d as td
        >>> side = td.HeterojunctionCaptureSide(name="inp", S_n=1e3, S_p=1e3)
    """

    name: str = Field(
        title="Side name",
        description="Name of the structure on this side of the heterojunction when the "
        "condition is placed with a :class:`.StructureStructureInterface`, or of its "
        "medium when placed with a :class:`.MediumMediumInterface`.",
    )
    S_n: NonNegativeFloat = Field(
        title="Electron capture velocity",
        description="Velocity at which the interface trap captures electrons from this "
        "side. Zero closes the electron channel to this side.",
        json_schema_extra={"units": "cm/s"},
    )
    S_p: NonNegativeFloat = Field(
        title="Hole capture velocity",
        description="Velocity at which the interface trap captures holes from this "
        "side. Zero closes the hole channel to this side.",
        json_schema_extra={"units": "cm/s"},
    )


class HeterojunctionSurfaceShockleyReedHallRecombination(Tidy3dBaseModel):
    """
    Shockley-Read-Hall (SRH) recombination through a single interface trap level
    shared by the two sides of a heterojunction.

    Notes
    -----

        One trap level at energy ``E_t`` exchanges carriers with both sides of
        the interface [1]_ [2]_. For side :math:`k`, with interface carrier
        densities :math:`n_k` and :math:`p_k` and trap occupancy :math:`f`,
        the net electron and hole capture rates per unit area are

        .. math::

           U_{n,k} = S_{n,k} \\left[ n_k (1 - f) - n_{1,k} f \\right],
           \\qquad
           U_{p,k} = S_{p,k} \\left[ p_k f - p_{1,k} (1 - f) \\right].

        In steady state the trap captures as many electrons as holes,
        :math:`\\sum_k U_{n,k} = \\sum_k U_{p,k}`, which fixes :math:`f` and
        gives the net recombination rate

        .. math::

           R_s = \\frac{A_n A_p - B_n B_p}{A_n + B_n + A_p + B_p}

        with

        .. math::

           A_n = \\sum_k S_{n,k} n_k, \\quad
           B_n = \\sum_k S_{n,k} n_{1,k}, \\quad
           A_p = \\sum_k S_{p,k} p_k, \\quad
           B_p = \\sum_k S_{p,k} p_{1,k}.

        ``E_t`` is measured from the intrinsic Fermi level of the side named by
        ``E_t_reference``. The trap-level concentrations :math:`n_{1,k}` and
        :math:`p_{1,k}` of each side follow from that one trap energy through
        the side's own band edges, so the rate vanishes in equilibrium. Under
        Fermi-Dirac statistics they carry each side's degeneracy factor.

        Each side captures at its own full velocities. A side with zero velocities drops
        out, which leaves one-sided SRH. For two identical materials with equal velocities
        on both sides, the rate under Boltzmann statistics would be twice that of
        :class:`SurfaceShockleyReedHallRecombination` at the same velocities, so one
        measured interface velocity ``S`` corresponds to ``S / 2`` on each side. At a
        type-II (staggered) interface the trap recombines electrons of one side with holes
        of the other.

        Place the condition with a :class:`.StructureStructureInterface` or a
        :class:`.MediumMediumInterface` whose two names are the ``sides`` names, in either
        order. The two sides must be :class:`.SemiconductorMedium` materials that differ in
        ``N_c``, ``N_v``, ``E_g`` or ``electron_affinity``. Doping alone does not make a
        heterojunction. Free surfaces, semiconductor/insulator interfaces and junctions
        between regions of the same material take
        :class:`SurfaceShockleyReedHallRecombination` instead. The model has no field
        enhancement and cannot share a placement with a :class:`.VoltageBC` or
        :class:`.CurrentBC`.

    Note
    ----
    The model is supported only by the accelerated solver.

    Example
    -------
        >>> import tidy3d as td
        >>> sr = td.HeterojunctionSurfaceShockleyReedHallRecombination(
        ...     E_t=0.1,
        ...     E_t_reference="inp",
        ...     sides=(
        ...         td.HeterojunctionCaptureSide(name="inp", S_n=1e3, S_p=1e3),
        ...         td.HeterojunctionCaptureSide(name="ingaas", S_n=4e2, S_p=1e3),
        ...     ),
        ... )

    References
    ----------
        .. [1] H. J. Pauwels and G. Vanhoutte, "The influence of interface state
               and energy barriers on the efficiency of heterojunction solar
               cells," J. Phys. D: Appl. Phys. 11(5), 649-667 (1978).
               DOI: 10.1088/0022-3727/11/5/009.
        .. [2] R. Stangl, C. Leendertz, and J. Haschke, "Numerical simulation of
               solar cells and solar cell characterization methods: the
               open-source on demand program AFORS-HET," in Solar Energy,
               R. D. Rugescu (ed.), InTech (2010), Sec. 4.3.3.
               DOI: 10.5772/8073.
    """

    E_t: float = Field(
        default=0.0,
        title="Trap level relative to intrinsic Fermi",
        description="Energy of the interface trap level relative to the intrinsic "
        "Fermi level of the side named by ``E_t_reference``. ``0`` is mid-gap of that side, "
        "and positive values lie above it. A value outside -1.5 eV to 1.5 eV draws a warning.",
        json_schema_extra={"units": "eV"},
    )
    E_t_reference: str = Field(
        title="Trap level reference side",
        description="Name of the side, one of the ``sides`` names, whose intrinsic "
        "Fermi level ``E_t`` is measured from.",
    )
    sides: tuple[HeterojunctionCaptureSide, HeterojunctionCaptureSide] = Field(
        title="Capture sides",
        description="The two sides of the heterojunction, each named and with the "
        "velocities at which the interface trap captures carriers from it. The order "
        "does not matter.",
    )


SurfaceRecombinationModelType = (
    SurfaceShockleyReedHallRecombination | HeterojunctionSurfaceShockleyReedHallRecombination
)


class SelberherrImpactIonization(Tidy3dBaseModel):
    """
    Impact ionization with Chynoweth's law, after Selberherr.

    Notes
    -----

        The generation rate is [1]_ [2]_

        .. math::

            G_{II} = \\frac{\\alpha_n |\\mathbf{J}_n| + \\alpha_p |\\mathbf{J}_p|}{q}, \\qquad
            \\alpha_\\nu = \\alpha_\\nu^\\infty \\exp \\left[ -\\left(
            \\frac{E_\\nu^{crit}}{F_\\nu} \\right)^{\\beta_\\nu} \\right], \\quad \\nu = n, p,

        where :math:`\\mathbf{J}_\\nu` is the current density of carrier :math:`\\nu`. The
        parameters do not depend on temperature. ``formulation`` selects the driving force
        :math:`F_\\nu`. ``"Selberherr"`` uses the conduction band edge gradient
        :math:`|\\nabla E_c|/q` for both carriers. ``"PQ"``, the default, uses its projection on
        the current direction of each carrier,
        :math:`\\nabla E_c \\cdot \\mathbf{J}_\\nu / (q |\\mathbf{J}_\\nu|)`, as in Palankovski
        and Quay [3]_. The coefficient is zero where the projection is negative.
        ``"GradQuasiFermi"`` uses the quasi-Fermi level gradient :math:`|\\nabla E_{F\\nu}|/q`
        of each carrier.

        :math:`E_c` includes half the band-gap narrowing, so where the narrowing is uniform
        :math:`\\nabla E_c / q` is the electric field. Gradients are taken within one material,
        so a band offset at a heterojunction does not drive ionization.

    Note
    ----
    ``"GradQuasiFermi"`` is supported only by the accelerated solver. With ``"Selberherr"`` and
    ``"PQ"``, the legacy solver uses the electric field in place of :math:`\\nabla E_c / q`.

    Example
    -------
        Silicon values of van Overstraeten and de Man [4]_:

        >>> import tidy3d as td
        >>> impact_si = td.SelberherrImpactIonization(
        ...     alpha_n_inf=7.03e5,
        ...     alpha_p_inf=1.582e6,
        ...     E_n_crit=1.231e6,
        ...     E_p_crit=2.036e6,
        ...     beta_n=1,
        ...     beta_p=1,
        ...     formulation="PQ",
        ... )

    References
    ----------
        .. [1] S. Selberherr, Analysis and Simulation of Semiconductor Devices, Springer, Vienna
               (1984). DOI: 10.1007/978-3-7091-8752-4.
        .. [2] A. G. Chynoweth, "Ionization rates for electrons and holes in silicon," Physical
               Review 109(5), 1537-1540 (1958). DOI: 10.1103/PhysRev.109.1537.
        .. [3] V. Palankovski and R. Quay, Analysis and Simulation of Heterostructure Devices,
               Springer, Vienna (2004). DOI: 10.1007/978-3-7091-0560-3.
        .. [4] R. van Overstraeten and H. de Man, "Measurement of the ionization rates in
               diffused silicon p-n junctions," Solid-State Electronics 13(5), 583-608 (1970).
               DOI: 10.1016/0038-1101(70)90139-5.
    """

    alpha_n_inf: PositiveFloat = Field(
        title="Electron ionization coefficient at infinite field",
        description="Electron ionization coefficient :math:`\\alpha_n^\\infty` at infinite field.",
        json_schema_extra={"units": "1/cm"},
    )
    alpha_p_inf: PositiveFloat = Field(
        title="Hole ionization coefficient at infinite field",
        description="Hole ionization coefficient :math:`\\alpha_p^\\infty` at infinite field.",
        json_schema_extra={"units": "1/cm"},
    )
    E_n_crit: PositiveFloat = Field(
        title="Critical electric field for electrons",
        description="Critical field :math:`E_n^{crit}` of electrons.",
        json_schema_extra={"units": "V/cm"},
    )
    E_p_crit: PositiveFloat = Field(
        ...,
        title="Critical electric field for holes",
        description="Critical field :math:`E_p^{crit}` of holes.",
        json_schema_extra={"units": "V/cm"},
    )
    beta_n: PositiveFloat = Field(
        title="Exponent for electrons",
        description="Exponent :math:`\\beta_n` of electrons.",
    )
    beta_p: PositiveFloat = Field(
        title="Exponent for holes",
        description="Exponent :math:`\\beta_p` of holes.",
    )

    formulation: Literal["Selberherr", "PQ", "GradQuasiFermi"] = Field(
        default="PQ",
        title="Formulation",
        description="Driving force of the ionization coefficients. 'Selberherr' uses the "
        "magnitude of the conduction band edge gradient, 'PQ' its projection on the current "
        "direction of each carrier, and 'GradQuasiFermi' the magnitude of the quasi-Fermi level "
        "gradient of each carrier. 'GradQuasiFermi' is supported only by the accelerated "
        "solver.",
    )
