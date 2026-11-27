from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pydantic import Field, NonNegativeFloat, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.constants import ELECTRON_VOLT, PERCMCUBE, VOLT

TemperatureType = float | Sequence[float] | np.ndarray


# Energy band-gap models
class ConstantEnergyBandGap(Tidy3dBaseModel):
    """Temperature-independent band gap.

    Example
    -------
    >>> import tidy3d as td
    >>> band_gap = td.ConstantEnergyBandGap(eg=1.11)
    >>> band_gap.band_gap_energy(temperature=400.0)
    1.11
    """

    eg: PositiveFloat = Field(
        title="Band Gap",
        description="Band gap :math:`E_g`.",
        json_schema_extra={"units": ELECTRON_VOLT},
    )

    def band_gap_energy(self, temperature: TemperatureType) -> float | np.ndarray:
        """Energy band gap in eV at the requested temperature(s) in Kelvin."""
        temperature = np.asarray(temperature, dtype=float)
        eg = np.full(np.shape(temperature), self.eg, dtype=float)
        return eg.item() if eg.ndim == 0 else eg


class VarshniEnergyBandGap(Tidy3dBaseModel):
    """
    Temperature-dependent band gap of Varshni.

    Notes
    -----
    .. math::

        E_g(T) = E_g(0) - \\frac{\\alpha T^2}{T + \\beta}

    where :math:`T` is the lattice temperature [1]_.

    Example
    -------
    Silicon values of Thurmond [2]_:

    >>> import tidy3d as td
    >>> band_gap_si = td.VarshniEnergyBandGap(eg_0=1.17, alpha=4.73e-4, beta=636.0)
    >>> round(band_gap_si.band_gap_energy(temperature=300.0), 4)
    1.1245

    References
    ----------

        .. [1] Y. P. Varshni, "Temperature dependence of the energy gap in semiconductors,"
               Physica 34(1), 149-154 (1967). DOI: 10.1016/0031-8914(67)90062-6.

        .. [2] C. D. Thurmond, "The standard thermodynamic functions for the formation of
               electrons and holes in Ge, Si, GaAs, and GaP," Journal of The Electrochemical
               Society 122(8), 1133-1141 (1975). DOI: 10.1149/1.2134410.

    """

    eg_0: PositiveFloat = Field(
        title="Band Gap at 0 K",
        description="Band gap :math:`E_g(0)` at 0 K.",
        json_schema_extra={"units": ELECTRON_VOLT},
    )

    alpha: PositiveFloat = Field(
        title="Varshni Alpha Coefficient",
        description="Varshni coefficient :math:`\\alpha`.",
        json_schema_extra={"units": "eV/K"},
    )

    beta: PositiveFloat = Field(
        title="Varshni Beta Coefficient",
        description="Varshni coefficient :math:`\\beta`.",
        json_schema_extra={"units": "K"},
    )

    def band_gap_energy(self, temperature: TemperatureType) -> float | np.ndarray:
        """Energy band gap in eV at the requested temperature(s) in Kelvin."""
        temperature = np.asarray(temperature, dtype=float)
        eg = self.eg_0 - self.alpha * temperature**2 / (temperature + self.beta)
        return eg.item() if eg.ndim == 0 else eg


# Band-gap narrowing models
class SlotboomBandGapNarrowing(Tidy3dBaseModel):
    """
    Slotboom band-gap narrowing.

    Notes
    ------
        The narrowing depends on the total doping :math:`N = N_d + N_a` [1]_ [2]_:

        .. math::

            \\Delta E_g = V_{1,bgn} \\left[ \\ln \\frac{N}{N_{2,bgn}}
            + \\sqrt{\\left( \\ln \\frac{N}{N_{2,bgn}} \\right)^2 + C_{2,bgn}} \\right]

        where :math:`N \\geq N_{min}`, and :math:`\\Delta E_g = 0` elsewhere. :math:`N_{min}` is
        ``min_N``. The narrowing lowers the conduction band edge and raises the valence band edge
        by :math:`\\Delta E_g / 2` each.

        This is an apparent narrowing: its parameters fit the measured
        :math:`n_0 p_0 = n_i^2 \\exp(\\Delta E_g / k_B T)` of heavily doped silicon, read with
        Boltzmann statistics and fully ionized dopants. With ``fermi_dirac=True`` the solver
        uses the larger narrowing

        .. math::

            \\Delta E_g^{FD} = \\Delta E_g - k_B T \\ln \\frac{F_{1/2}(\\eta)}{e^{\\eta}}, \\qquad
            \\eta = F_{1/2}^{-1} \\left( \\frac{|N_d - N_a|}{N_{maj}} \\right),

        so that the majority-carrier degeneracy is not counted twice [3]_. :math:`F_{1/2}` is the
        normalized Fermi-Dirac integral, :math:`N_{maj}` is :math:`N_c` where :math:`N_d > N_a`
        and :math:`N_v` otherwise, and :math:`T` is the lattice temperature. Both statistics then
        give the same :math:`n_0 p_0` in neutral material.

        Where the medium sets ``donor_ionization`` or ``acceptor_ionization``, the neutral
        majority-carrier density :math:`n_{maj}` is lower than :math:`|N_d - N_a|`, and with
        either statistics the solver uses

        .. math::

            \\Delta E_g' = \\Delta E_g + k_B T \\left(\\eta_{maj}
            - \\ln \\frac{|N_d - N_a|}{N_{maj}}\\right),

        where :math:`\\eta_{maj}` is :math:`F_{1/2}^{-1}(n_{maj}/N_{maj})` with Fermi-Dirac
        statistics and :math:`\\ln(n_{maj}/N_{maj})` with Boltzmann statistics. Neutral material
        then keeps the minority-carrier density the narrowing was fitted to. With full
        ionization this reduces to the expressions above.

        The accelerated solver warns when two semiconductors that may touch have the same
        ``N_c``, ``N_v``, ``E_g`` and ``electron_affinity`` but different ``delta_E_g``. Give
        them the same ``delta_E_g``.

    Note
    ----
    The legacy solver applies the narrowing only where :math:`N \\geq N_{2,bgn}` and ignores
    ``min_N``. With ``fermi_dirac=True`` it applies :math:`\\Delta E_g` unchanged.

    Example
    -------
        Silicon values of Klaassen et al. [2]_:

        >>> import tidy3d as td
        >>> bgn_si = td.SlotboomBandGapNarrowing(
        ...    v1=6.92 * 1e-3,
        ...    n2=1.3e17,
        ...    c2=0.5,
        ...    min_N=1e15,
        ... )

    References
    ----------

        .. [1] J. W. Slotboom and H. C. de Graaff, "Measurements of bandgap narrowing in Si
               bipolar transistors," Solid-State Electronics 19(10), 857-862 (1976).
               DOI: 10.1016/0038-1101(76)90043-5.

        .. [2] D. B. M. Klaassen, J. W. Slotboom, and H. C. de Graaff, "Unified apparent
               bandgap narrowing in n- and p-type silicon," Solid-State Electronics 35(2),
               125-129 (1992). DOI: 10.1016/0038-1101(92)90051-D.

        .. [3] D. Yan and A. Cuevas, "Empirical determination of the energy band gap narrowing
               in highly doped n+ silicon," Journal of Applied Physics 114(4), 044508 (2013).
               DOI: 10.1063/1.4816694.
    """

    v1: PositiveFloat = Field(
        title=":math:`V_{1,bgn}` parameter",
        description="Energy scale :math:`V_{1,bgn}` of the narrowing.",
        json_schema_extra={"units": VOLT},
    )

    n2: PositiveFloat = Field(
        title=":math:`N_{2,bgn}` parameter",
        description="Reference doping :math:`N_{2,bgn}`.",
        json_schema_extra={"units": PERCMCUBE},
    )

    c2: float = Field(
        title=":math:`C_{2,bgn}` parameter",
        description="Parameter :math:`C_{2,bgn}`.",
    )

    min_N: NonNegativeFloat = Field(
        title="Minimum total doping",
        description="Total doping :math:`N_{min}` below which there is no narrowing.",
        json_schema_extra={"units": PERCMCUBE},
    )
