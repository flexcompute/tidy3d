from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from pydantic import Field, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.constants import HBAR, K_B, M_E_EV, PERCMCUBE
from tidy3d.exceptions import DataError

um_3_to_cm_3 = 1e12  # conversion factor from micron^(-3) to cm^(-3)
DOS_aux_const = 2.0 * np.power((M_E_EV * K_B) / (2 * np.pi * HBAR * HBAR), 1.5) * um_3_to_cm_3


class EffectiveDOS(Tidy3dBaseModel, ABC):
    """Abstract class for the effective density of states"""

    @abstractmethod
    def calc_eff_dos(self, T: float) -> None:
        """Abstract method to calculate the effective density of states."""

    def get_effective_DOS(self, T: float) -> float:
        if T <= 0:
            raise DataError(
                f"Incorrect temperature value ({T}) for the effective density of states calculation."
            )

        return self.calc_eff_dos(T)


class ConstantEffectiveDOS(EffectiveDOS):
    """Temperature-independent effective density of states.

    Example
    -------
    >>> import tidy3d as td
    >>> n_c = td.ConstantEffectiveDOS(N=2.86e19)
    """

    N: PositiveFloat = Field(
        title="Effective DOS",
        description="Effective density of states.",
        json_schema_extra={"units": PERCMCUBE},
    )

    def calc_eff_dos(self, T: float) -> float:
        return self.N


class IsotropicEffectiveDOS(EffectiveDOS):
    """Effective density of states of one parabolic band with an isotropic effective mass.

    Notes
    -----

    .. math::

        N_{\\text{eff}} = 2 \\left( \\frac{m_{\\text{eff}} m_0 k_B T}{2 \\pi \\hbar^2} \\right)^{3/2}

    where :math:`m_0` is the free electron mass and :math:`T` the lattice temperature.

    Example
    -------
    >>> import tidy3d as td
    >>> n_v = td.IsotropicEffectiveDOS(m_eff=1.0)
    """

    m_eff: PositiveFloat = Field(
        ...,
        title="Effective mass",
        description="Effective mass :math:`m_{\\text{eff}}` in units of the free electron mass "
        ":math:`m_0`.",
    )

    def calc_eff_dos(self, T: float) -> float:
        return np.power(self.m_eff * T, 1.5) * DOS_aux_const


class MultiValleyEffectiveDOS(EffectiveDOS):
    """Effective density of states of equivalent parabolic valleys with anisotropic effective masses.

    Notes
    -----

    .. math::

       N_{\\text{eff}} = 2 N_{\\text{valley}} \\left( m_{\\text{eff,long}} m_{\\text{eff,trans}}^2 \\right)^{1/2} \\left( \\frac{m_0 k_B T}{2 \\pi \\hbar^2} \\right)^{3/2}

    where :math:`m_0` is the free electron mass and :math:`T` the lattice temperature.

    Example
    -------
    >>> import tidy3d as td
    >>> n_c = td.MultiValleyEffectiveDOS(m_eff_long=1.58, m_eff_trans=0.082, N_valley=4)
    """

    m_eff_long: PositiveFloat = Field(
        title="Longitudinal effective mass",
        description="Longitudinal effective mass :math:`m_{\\text{eff,long}}` of one valley in "
        "units of the free electron mass :math:`m_0`.",
    )

    m_eff_trans: PositiveFloat = Field(
        title="Transverse effective mass",
        description="Transverse effective mass :math:`m_{\\text{eff,trans}}` of one valley in "
        "units of the free electron mass :math:`m_0`.",
    )

    N_valley: PositiveFloat = Field(
        title="Number of valleys", description="Number of equivalent valleys."
    )

    def calc_eff_dos(self, T: float) -> float:
        return (
            self.N_valley
            * np.power(self.m_eff_long * self.m_eff_trans * self.m_eff_trans, 0.5)
            * np.power(T, 1.5)
            * DOS_aux_const
        )


class DualValleyEffectiveDOS(EffectiveDOS):
    """Effective density of states of light- and heavy-hole bands with isotropic effective masses.

    Notes
    -----

    .. math::

       N_{\\text{eff}} = 2 \\left( \\frac{m_{\\text{eff,lh}} m_0 k_B T}{2 \\pi \\hbar^2} \\right)^{3/2} + 2 \\left( \\frac{m_{\\text{eff,hh}} m_0 k_B T}{2 \\pi \\hbar^2} \\right)^{3/2}

    where :math:`m_0` is the free electron mass and :math:`T` the lattice temperature.

    Note
    ----
    The model is supported only by the accelerated solver.

    Example
    -------
    >>> import tidy3d as td
    >>> n_v = td.DualValleyEffectiveDOS(m_eff_lh=0.043, m_eff_hh=0.33)
    """

    m_eff_lh: PositiveFloat = Field(
        ...,
        title="Light hole effective mass",
        description="Light-hole effective mass :math:`m_{\\text{eff,lh}}` in units of the free "
        "electron mass :math:`m_0`.",
    )

    m_eff_hh: PositiveFloat = Field(
        ...,
        title="Heavy hole effective mass",
        description="Heavy-hole effective mass :math:`m_{\\text{eff,hh}}` in units of the free "
        "electron mass :math:`m_0`.",
    )

    def calc_eff_dos(self, T: float) -> float:
        return (np.power(self.m_eff_lh * T, 1.5) + np.power(self.m_eff_hh * T, 1.5)) * DOS_aux_const
