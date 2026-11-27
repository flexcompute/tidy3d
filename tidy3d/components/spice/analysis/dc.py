"""
This class defines standard SPICE electrical_analysis types (electrical simulations configurations).
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.data.data_array import SpatialDataArray
from tidy3d.constants import KELVIN
from tidy3d.log import log

# 'ChargeToleranceSpec' fields that only configure the iterative linear solver, and so mean
# nothing once the Jacobian is factorized. The nonlinear controls ('rel_tol', the CFL and
# pseudo-step settings) still apply on both paths and are deliberately absent.
ITERATIVE_ONLY_TOLERANCE_FIELDS = ("max_iters", "preconditioner_iterations", "linear_rel_tol")


class ChargeToleranceSpec(Tidy3dBaseModel):
    """
    Tolerances and iteration settings of the charge solver.

    Notes
    -----
    The defaults are set for the accelerated solver. See :ref:`charge-accelerated-solver` for
    guidance on each setting and for troubleshooting. Settings tuned for the legacy solver do
    not carry over. See :ref:`charge-legacy-migration`.

    Example
    -------
    >>> import tidy3d as td
    >>> charge_settings = td.ChargeToleranceSpec()
    """

    abs_tol: PositiveFloat = Field(
        default=1e10,
        title="Absolute tolerance.",
        description="Used only by the legacy solver, as the absolute tolerance of its "
        "nonlinear solve.",
    )

    rel_tol: PositiveFloat = Field(
        default=1e-10,
        title="Convergence tolerance.",
        description="Convergence tolerance. It bounds the normalized residual of each of the "
        "Poisson, electron and hole equations and is the only convergence criterion. Keep it "
        "at ``1e-10`` or tighter. A looser value emits a warning and returns an inaccurate "
        "solution. Small currents such as leakage need ``1e-12`` or tighter. On the legacy "
        "solver it is the relative tolerance of the nonlinear solve, "
        "used together with ``abs_tol``.",
    )

    max_iters: PositiveInt = Field(
        default=120,
        title="Maximum number of iterations.",
        description="On the accelerated solver, the iteration limit of the iterative "
        "linear solver at each nonlinear iteration. It does not limit the nonlinear "
        "iterations, which ``max_pseudo_steps`` does, and it is ignored by the direct "
        "linear solver, the default (see ``HeatChargeSimulation.linear_solver``). On the "
        "legacy solver, the maximum number of nonlinear iterations at each bias point.",
    )

    ramp_up_iters: PositiveInt = Field(
        default=1,
        title="Ramp-up iterations.",
        description="Number of steps over which the doping is raised to its full value at "
        "the start of the solve. On the accelerated solver keep the default of 1. Higher "
        "values generally make convergence worse.",
    )

    max_pseudo_steps: PositiveInt = Field(
        default=60,
        title="Maximum pseudo steps.",
        description="Maximum number of nonlinear iterations at each bias point on the "
        "accelerated solver. Raise it when the residual is still decreasing at the last "
        "iteration.",
    )

    cfl_number: PositiveFloat = Field(
        default=1e9,
        title="CFL number.",
        description="Upper bound of the CFL number, which sets the pseudo-time damping of "
        "the nonlinear iterations on the accelerated solver. A higher CFL number means less "
        "damping. Do not set it below the default.",
    )

    cfl_min: PositiveFloat | None = Field(
        default=None,
        title="Minimum CFL number.",
        description="Lower bound of the CFL number on the accelerated solver. The solver "
        "adapts the CFL number between ``cfl_min`` and ``cfl_number`` during the nonlinear "
        "iterations. ``None`` (the default) means 1. Setting ``cfl_min`` equal to "
        "``cfl_number`` holds the CFL number constant.",
    )

    preconditioner_iterations: PositiveInt = Field(
        default=50,
        title="Preconditioner iterations.",
        description="Iteration limit of the preconditioner of the iterative linear solver "
        "on the accelerated solver. It is ignored by the direct linear solver, the default "
        "(see ``HeatChargeSimulation.linear_solver``).",
    )

    linear_rel_tol: float = Field(
        default=1e-2,
        gt=0,
        lt=1,
        title="Linear solver relative tolerance.",
        description="Factor by which the iterative linear solver reduces the residual of "
        "the linear system at each nonlinear iteration on the accelerated solver. A smaller "
        "value makes each nonlinear iteration more accurate and more expensive. It is "
        "ignored by the direct linear solver, the default (see "
        "``HeatChargeSimulation.linear_solver``).",
    )

    @model_validator(mode="after")
    def _warn_non_default_solver_params(self) -> ChargeToleranceSpec:
        """Warn when solver parameters differ from their defaults."""
        field_names = (
            "max_pseudo_steps",
            "cfl_number",
            "cfl_min",
            "preconditioner_iterations",
        )
        fields = type(self).model_fields
        changed = [name for name in field_names if getattr(self, name) != fields[name].default]
        if changed:
            log.warning(
                f"Non-default values detected for {', '.join(changed)} in "
                "'ChargeToleranceSpec'. Settings different than the defaults can lead to "
                "long simulation times, lack of convergence, and divergence."
            )
        return self

    @model_validator(mode="after")
    def _warn_loose_rel_tol(self) -> ChargeToleranceSpec:
        """Warn when ``rel_tol`` is looser than its default."""
        default = type(self).model_fields["rel_tol"].default
        if self.rel_tol > default:
            log.warning(
                f"'rel_tol' ({self.rel_tol:g}) in 'ChargeToleranceSpec' is looser than the "
                f"default ({default:g}). The solve may stop before it has converged, which "
                "can give inaccurate results, particularly for small currents.",
                log_once=True,
            )
        return self

    @model_validator(mode="after")
    def _warn_cfl_min_above_max(self) -> ChargeToleranceSpec:
        """Warn when ``cfl_min`` exceeds ``cfl_number`` (the adaptive-CFL upper bound)."""
        if self.cfl_min is not None and self.cfl_min > self.cfl_number:
            log.warning(
                f"'cfl_min' ({self.cfl_min}) is greater than 'cfl_number' "
                f"({self.cfl_number}) in 'ChargeToleranceSpec'. The adaptive CFL "
                "controller expects cfl_min <= cfl_number; with these bounds "
                "inverted the controller will clamp to the (smaller) upper bound "
                "every step and the solver may not behave as intended."
            )
        return self


class SteadyChargeDCAnalysis(Tidy3dBaseModel):
    """
    Steady-state DC analysis of a charge simulation.

    Notes
    -----
        Without ``temperature`` (the default), the lattice temperature is solved together
        with the charge transport, including the heat the device generates.

        A ``temperature`` field prescribes the lattice temperature instead. The
        temperature-dependent models are evaluated on it and no thermal solve runs. With a
        :class:`.SelfHeatingMonitor` on the charge simulation, this lets you alternate
        between charge and heat simulations yourself.

        For a uniform lattice temperature, use :class:`.IsothermalSteadyChargeDCAnalysis`.

    Example
    -------
    >>> import numpy as np
    >>> import tidy3d as td
    >>> T = td.SpatialDataArray(
    ...     300 + np.zeros((2, 2, 2)), coords=dict(x=[0, 1], y=[0, 1], z=[0, 1])
    ... )
    >>> analysis = td.SteadyChargeDCAnalysis(temperature=T)
    """

    # Overridden per family (see 'ac.py'): answering an SSAC user with the DC class would have
    # them drop 'freqs'. A name, not the class, because 'ac' imports this module -- naming
    # 'IsothermalSSACAnalysis' here would be a cycle.
    _isothermal_equivalent: ClassVar[str] = "IsothermalSteadyChargeDCAnalysis"

    temperature: SpatialDataArray | None = Field(
        default=None,
        title="Prescribed lattice temperature",
        description="Prescribed, spatially varying lattice temperature. When ``None`` (the "
        "default), the lattice temperature is solved together with the charge transport. "
        "When set, the temperature-dependent models are evaluated on this field and no "
        "thermal solve runs. Points outside the field's bounding box take the nearest value "
        "on its boundary. It requires the accelerated solver.",
        json_schema_extra={"units": KELVIN},
    )

    tolerance_settings: ChargeToleranceSpec = Field(
        default=ChargeToleranceSpec(),
        title="Tolerance settings",
        description="Tolerances and iteration settings of the charge solver.",
    )

    convergence_dv: PositiveFloat = Field(
        default=1.0,
        title="Bias step.",
        description="Largest bias step. On the accelerated solver, the first solve raises "
        "every contact held at a single voltage from 0 V in steps of at most "
        "``convergence_dv``, and a simulation with a single voltage is approached in these "
        "steps too. A sweep starts from 0 V, and where two consecutive points are further "
        "apart than ``convergence_dv``, intermediate points are solved. The intermediate "
        "points are left out of the output. The legacy solver ramps every requested bias "
        "from 0 V in steps of ``convergence_dv``.",
    )

    fermi_dirac: bool = Field(
        default=False,
        title="Fermi-Dirac statistics",
        description="Use Fermi-Dirac statistics for the carrier densities. When ``False`` "
        "(the default), Boltzmann statistics are used. Fermi-Dirac statistics are needed "
        "where a quasi-Fermi level approaches or enters a band, as in degenerately doped "
        "regions. See :class:`SlotboomBandGapNarrowing` for how its narrowing is converted "
        "under Fermi-Dirac statistics.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_scalar_temperature(cls, data: Any) -> Any:
        """Point a scalar ``temperature`` at the isothermal spec that actually takes one.

        The bare pydantic union error names neither class. Inherited by every subclass, so
        it must exempt the isothermal specs, where a scalar is correct -- including
        ``IsothermalSSACAnalysis``, which reaches that exemption by inheritance.
        """
        if not isinstance(data, dict) or issubclass(cls, IsothermalSteadyChargeDCAnalysis):
            return data
        temperature = data.get("temperature")
        if isinstance(temperature, (int, float, np.number)) and not isinstance(temperature, bool):
            raise ValueError(
                f"'{cls.__name__}.temperature' prescribes a spatially varying lattice "
                f"temperature and expects a 'SpatialDataArray', but got the scalar "
                f"{temperature}. For a uniform lattice temperature use "
                f"'{cls._isothermal_equivalent}(temperature={temperature})' instead."
            )
        return data


class IsothermalSteadyChargeDCAnalysis(SteadyChargeDCAnalysis):
    """
    Steady-state DC analysis of a charge simulation at a uniform lattice temperature.

    Notes
    -----
        No thermal solve runs.
    """

    temperature: PositiveFloat = Field(
        default=300,
        title="Temperature",
        description="Uniform lattice temperature. The carriers are at the lattice temperature.",
        json_schema_extra={"units": KELVIN},
    )
