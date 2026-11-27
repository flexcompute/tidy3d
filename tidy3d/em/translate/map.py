"""Lazy maps for backend Tidy3D schema translation."""

from __future__ import annotations

from enum import Enum
from importlib import import_module
from typing import Any, NamedTuple


class Tidy3DSolverTaskMap(str, Enum):
    """Backend-local copy of public Tidy3D task type strings."""

    FDTD = "FDTD"
    MODE_SOLVER = "MODE_SOLVER"
    HEAT = "HEAT"
    HEAT_CHARGE = "HEAT_CHARGE"
    EME = "EME"
    MODE = "MODE"
    VOLUME_MESH = "VOLUME_MESH"
    MODAL_CM = "MODAL_CM"
    ADAM_OPTIMIZER = "ADAM_OPTIMIZER"
    THERMAL_SYSTEM = "THERMAL_SYSTEM"


class Tidy3DSolverDataMap(str, Enum):
    """Backend-local result data family names."""

    FDTD = "FDTD"
    MODE_SOLVER = "MODE_SOLVER"
    MICROWAVE_MODE_SOLVER = "MICROWAVE_MODE_SOLVER"
    MODE = "MODE"
    EME = "EME"
    HEAT = "HEAT"
    HEAT_CHARGE = "HEAT_CHARGE"
    VOLUME_MESH = "VOLUME_MESH"
    ADAM_OPTIMIZER = "ADAM_OPTIMIZER"
    THERMAL_SYSTEM = "THERMAL_SYSTEM"


TASK_PUBLIC_CLASSES: dict[Tidy3DSolverTaskMap, str] = {
    Tidy3DSolverTaskMap.FDTD: "tidy3d:Simulation",
    Tidy3DSolverTaskMap.MODE_SOLVER: "tidy3d.plugins.mode:ModeSolver",
    Tidy3DSolverTaskMap.HEAT: "tidy3d:HeatSimulation",
    Tidy3DSolverTaskMap.HEAT_CHARGE: "tidy3d:HeatChargeSimulation",
    Tidy3DSolverTaskMap.EME: "tidy3d:EMESimulation",
    Tidy3DSolverTaskMap.MODE: "tidy3d:ModeSimulation",
    Tidy3DSolverTaskMap.VOLUME_MESH: "tidy3d:VolumeMesher",
    Tidy3DSolverTaskMap.MODAL_CM: (
        "tidy3d.plugins.smatrix.component_modelers.modal:ModalComponentModeler"
    ),
    Tidy3DSolverTaskMap.ADAM_OPTIMIZER: "tidy3d.plugins.invdes.optimizer:AdamOptimizer",
    Tidy3DSolverTaskMap.THERMAL_SYSTEM: "tidy3d.components.thermal_system.simulation:ThermalSystemSimulation",
}

TASK_SCHEMA_CLASSES: dict[Tidy3DSolverTaskMap, str] = {
    Tidy3DSolverTaskMap.FDTD: "flexcompute.solver.fdtd.schema.model:Simulation",
    Tidy3DSolverTaskMap.MODE_SOLVER: ("flexcompute.solver.mode.schema.mode_solver:ModeSolver"),
    Tidy3DSolverTaskMap.HEAT: ("flexcompute.solver.heat_charge.schema.heat:HeatSimulation"),
    Tidy3DSolverTaskMap.HEAT_CHARGE: (
        "flexcompute.solver.heat_charge.schema.heat_charge:HeatChargeSimulation"
    ),
    Tidy3DSolverTaskMap.EME: "flexcompute.solver.eme.schema.simulation:EMESimulation",
    Tidy3DSolverTaskMap.MODE: "flexcompute.solver.mode.schema.simulation:ModeSimulation",
    Tidy3DSolverTaskMap.VOLUME_MESH: "flexcompute.em.schema.tidy3d.components.tcad.mesher:VolumeMesher",
    Tidy3DSolverTaskMap.MODAL_CM: (
        "flexcompute.solver.component_modeler.schema:ComponentModelerTaskInput"
    ),
    Tidy3DSolverTaskMap.ADAM_OPTIMIZER: ("flexcompute.em.invdes.schema.optimizer:AdamOptimizer"),
    Tidy3DSolverTaskMap.THERMAL_SYSTEM: (
        "flexcompute.solver.thermal_system.schema.thermal_system:ThermalSystemSimulation"
    ),
}

TASK_CONVERTERS: dict[Tidy3DSolverTaskMap, tuple[str, str]] = {
    Tidy3DSolverTaskMap.FDTD: (
        "tidy3d.em.translate.fdtd.task:from_task",
        "tidy3d.em.translate.fdtd.task:to_task",
    ),
    Tidy3DSolverTaskMap.MODE_SOLVER: (
        "tidy3d.em.translate.mode_solver.task:from_task",
        "tidy3d.em.translate.mode_solver.task:to_task",
    ),
    Tidy3DSolverTaskMap.HEAT: (
        "tidy3d.em.translate.heat.task:from_task",
        "tidy3d.em.translate.heat.task:to_task",
    ),
    Tidy3DSolverTaskMap.HEAT_CHARGE: (
        "tidy3d.em.translate.heat_charge.task:from_task",
        "tidy3d.em.translate.heat_charge.task:to_task",
    ),
    Tidy3DSolverTaskMap.EME: (
        "tidy3d.em.translate.eme.task:from_task",
        "tidy3d.em.translate.eme.task:to_task",
    ),
    Tidy3DSolverTaskMap.MODE: (
        "tidy3d.em.translate.mode.task:from_task",
        "tidy3d.em.translate.mode.task:to_task",
    ),
    Tidy3DSolverTaskMap.VOLUME_MESH: (
        "tidy3d.em.translate.volume_mesh.task:from_task",
        "tidy3d.em.translate.volume_mesh.task:to_task",
    ),
    Tidy3DSolverTaskMap.MODAL_CM: (
        "tidy3d.em.translate.modal_cm.task:from_task",
        "tidy3d.em.translate.modal_cm.task:to_task",
    ),
    Tidy3DSolverTaskMap.ADAM_OPTIMIZER: (
        "tidy3d.em.translate.adam_optimizer.task:from_task",
        "tidy3d.em.translate.adam_optimizer.task:to_task",
    ),
    Tidy3DSolverTaskMap.THERMAL_SYSTEM: (
        "tidy3d.em.translate.thermal_system.task:from_task",
        "tidy3d.em.translate.thermal_system.task:to_task",
    ),
}

DATA_PUBLIC_CLASSES: dict[Tidy3DSolverDataMap, str] = {
    Tidy3DSolverDataMap.FDTD: "tidy3d.components.data.sim_data:SimulationData",
    Tidy3DSolverDataMap.MICROWAVE_MODE_SOLVER: (
        "tidy3d.components.microwave.data.monitor_data:MicrowaveModeSolverData"
    ),
    Tidy3DSolverDataMap.MODE_SOLVER: "tidy3d.components.data.monitor_data:ModeSolverData",
    Tidy3DSolverDataMap.HEAT: "tidy3d.components.tcad.data.sim_data:HeatSimulationData",
    Tidy3DSolverDataMap.HEAT_CHARGE: (
        "tidy3d.components.tcad.data.sim_data:HeatChargeSimulationData"
    ),
    Tidy3DSolverDataMap.EME: "tidy3d.components.eme.data.sim_data:EMESimulationData",
    Tidy3DSolverDataMap.MODE: "tidy3d.components.mode.data.sim_data:ModeSimulationData",
    Tidy3DSolverDataMap.VOLUME_MESH: "tidy3d.components.tcad.data.sim_data:VolumeMesherData",
    Tidy3DSolverDataMap.ADAM_OPTIMIZER: "tidy3d.plugins.invdes.result:InverseDesignResult",
    Tidy3DSolverDataMap.THERMAL_SYSTEM: "tidy3d.components.thermal_system.data:ThermalSystemSimulationData",
}

DATA_SCHEMA_CLASSES: dict[Tidy3DSolverDataMap, str] = {
    Tidy3DSolverDataMap.FDTD: "flexcompute.em.schema.tidy3d.components.data.sim_data:SimulationData",
    Tidy3DSolverDataMap.MICROWAVE_MODE_SOLVER: (
        "flexcompute.em.schema.tidy3d.components.microwave.data.monitor_data:MicrowaveModeSolverData"
    ),
    Tidy3DSolverDataMap.MODE_SOLVER: (
        "flexcompute.em.schema.tidy3d.components.data.monitor_data.mode.solver:ModeSolverData"
    ),
    Tidy3DSolverDataMap.HEAT: (
        "flexcompute.em.schema.tidy3d.components.tcad.data.sim_data:HeatSimulationData"
    ),
    Tidy3DSolverDataMap.HEAT_CHARGE: (
        "flexcompute.em.schema.tidy3d.components.tcad.data.sim_data:HeatChargeSimulationData"
    ),
    Tidy3DSolverDataMap.EME: (
        "flexcompute.em.schema.tidy3d.components.eme.data.sim_data:EMESimulationData"
    ),
    Tidy3DSolverDataMap.MODE: (
        "flexcompute.em.schema.tidy3d.components.mode.data.sim_data:ModeSimulationData"
    ),
    Tidy3DSolverDataMap.VOLUME_MESH: (
        "flexcompute.em.schema.tidy3d.components.tcad.data.sim_data:VolumeMesherData"
    ),
    Tidy3DSolverDataMap.ADAM_OPTIMIZER: "flexcompute.em.invdes.schema.result:InverseDesignResult",
    Tidy3DSolverDataMap.THERMAL_SYSTEM: (
        "flexcompute.solver.thermal_system.schema.data:ThermalSystemSimulationData"
    ),
}

DATA_CONVERTERS: dict[Tidy3DSolverDataMap, tuple[str, str]] = {
    Tidy3DSolverDataMap.FDTD: (
        "tidy3d.em.translate.fdtd.data:from_data",
        "tidy3d.em.translate.fdtd.data:to_data",
    ),
    Tidy3DSolverDataMap.MODE_SOLVER: (
        "tidy3d.em.translate.mode_solver.data:from_data",
        "tidy3d.em.translate.mode_solver.data:to_data",
    ),
    Tidy3DSolverDataMap.MICROWAVE_MODE_SOLVER: (
        "tidy3d.em.translate.mode_solver.data:from_data",
        "tidy3d.em.translate.mode_solver.data:to_data",
    ),
    Tidy3DSolverDataMap.HEAT: (
        "tidy3d.em.translate.heat.data:from_data",
        "tidy3d.em.translate.heat.data:to_data",
    ),
    Tidy3DSolverDataMap.HEAT_CHARGE: (
        "tidy3d.em.translate.heat_charge.data:from_data",
        "tidy3d.em.translate.heat_charge.data:to_data",
    ),
    Tidy3DSolverDataMap.EME: (
        "tidy3d.em.translate.eme.data:from_data",
        "tidy3d.em.translate.eme.data:to_data",
    ),
    Tidy3DSolverDataMap.MODE: (
        "tidy3d.em.translate.mode.data:from_data",
        "tidy3d.em.translate.mode.data:to_data",
    ),
    Tidy3DSolverDataMap.VOLUME_MESH: (
        "tidy3d.em.translate.volume_mesh.data:from_data",
        "tidy3d.em.translate.volume_mesh.data:to_data",
    ),
    Tidy3DSolverDataMap.ADAM_OPTIMIZER: (
        "tidy3d.em.translate.adam_optimizer.data:from_data",
        "tidy3d.em.translate.adam_optimizer.data:to_data",
    ),
    Tidy3DSolverDataMap.THERMAL_SYSTEM: (
        "tidy3d.em.translate.thermal_system.data:from_data",
        "tidy3d.em.translate.thermal_system.data:to_data",
    ),
}


class ComponentScope(NamedTuple):
    """Where a public class translates to, which facade checks it, and when.

    ``on_construction`` runs the full facade after every construction of the public
    class. Client policy validators stay on the public class. ``translator`` names a step
    the translation applies to the class's dumped data, wherever it is nested, before the
    schema validates it, such as a fold, so the rules check the translated form.
    """

    schema: str
    facade: str
    on_construction: bool = False
    translator: str | None = None


# The FDTD, EME and mode simulations translate with the same absorber on both sides of a
# zero-size axis folded into ``Periodic``.
ZERO_SIZE_AXIS_FOLD = "flexcompute.solver.fdtd.conversion.boundaries:fold_boundaries_for_zero_dims"

# Scopes that check every subclass, whatever family it belongs to, before the subclass's
# own scope. Each facade takes the core the model keeps, and these form no family: every
# geometry, including each Box subclass such as a monitor or a source, checks its core.
INHERITED_SCOPES: dict[str, str] = {
    "tidy3d.components.geometry.base.core:Geometry": "flexcompute.geometry.validation:validate",
}

# Component registration stays here, not on public model classes. Abstract roots
# mark families whose new subclasses must register their own schema explicitly.
COMPONENT_SCOPES: dict[str, ComponentScope | None] = {
    "tidy3d.components.eme.grid:EMEGridSpec": None,
    "tidy3d.components.eme.sweep:EMESweepSpec": None,
    "tidy3d.components.eme.grid:EMEModeSpec": ComponentScope(
        "flexcompute.em.eme.schema.grid:EMEModeSpec",
        "flexcompute.em.eme.validation:validate",
    ),
    "tidy3d.components.eme.grid:EMEUniformGrid": ComponentScope(
        "flexcompute.em.eme.schema.grid:EMEUniformGrid",
        "flexcompute.em.eme.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.eme.grid:EMEExplicitGrid": ComponentScope(
        "flexcompute.em.eme.schema.grid:EMEExplicitGrid",
        "flexcompute.em.eme.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.eme.grid:EMECompositeGrid": ComponentScope(
        "flexcompute.em.eme.schema.grid:EMECompositeGrid",
        "flexcompute.em.eme.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.eme.grid:EMEGrid": ComponentScope(
        "flexcompute.em.eme.schema.grid:EMEGrid",
        "flexcompute.em.eme.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.eme.sweep:EMELengthSweep": ComponentScope(
        "flexcompute.em.eme.schema.sweep:EMELengthSweep",
        "flexcompute.em.eme.validation:validate",
    ),
    "tidy3d.components.eme.sweep:EMEModeSweep": ComponentScope(
        "flexcompute.em.eme.schema.sweep:EMEModeSweep",
        "flexcompute.em.eme.validation:validate",
    ),
    "tidy3d.components.eme.sweep:EMEPeriodicitySweep": ComponentScope(
        "flexcompute.em.eme.schema.sweep:EMEPeriodicitySweep",
        "flexcompute.em.eme.validation:validate",
        on_construction=True,
    ),
    # medium
    "tidy3d.components.nonlinear:NonlinearSpec": ComponentScope(
        "flexcompute.em.material.nonlinear.schema.nonlinear:NonlinearSpec",
        "flexcompute.em.material.nonlinear.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.nonlinear:NonlinearSusceptibility": ComponentScope(
        "flexcompute.em.material.nonlinear.schema.nonlinear:NonlinearSusceptibility",
        "flexcompute.em.material.nonlinear.validation:validate",
        on_construction=True,
    ),
    # Off the construction path for performance: a 3-pole fit copies ``FastFitterData`` about 2000
    # times, and translating each copy makes the fit 46% slower (1.19 s to 1.74 s). The client keeps
    # a field adapter and a thin model check that call the core rules.
    "tidy3d.components.dispersion_fitter:AdvancedFastFitterParam": ComponentScope(
        "flexcompute.em.material.dispersion_fitter.schema.dispersion_fitter:AdvancedFastFitterParam",
        "flexcompute.em.material.dispersion_fitter.validation:validate",
    ),
    "tidy3d.components.dispersion_fitter:FastFitterData": ComponentScope(
        "flexcompute.em.material.dispersion_fitter.schema.dispersion_fitter:FastFitterData",
        "flexcompute.em.material.dispersion_fitter.validation:validate",
    ),
    "tidy3d.components.parameter_perturbation:ParameterPerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:ParameterPerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:PermittivityPerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:PermittivityPerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:IndexPerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:IndexPerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:ElectroOpticPerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:ElectroOpticPerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    # The abstract roots have no schema. The concrete classes below carry no rules, so their
    # facade reports nothing.
    "tidy3d.components.parameter_perturbation:AbstractPerturbation": None,
    "tidy3d.components.parameter_perturbation:HeatPerturbation": None,
    "tidy3d.components.parameter_perturbation:ChargePerturbation": None,
    "tidy3d.components.parameter_perturbation:AbstractDeltaModel": None,
    "tidy3d.components.parameter_perturbation:LinearHeatPerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:LinearHeatPerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:CustomHeatPerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:CustomHeatPerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:LinearChargePerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:LinearChargePerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:CustomChargePerturbation": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:CustomChargePerturbation",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.parameter_perturbation:NedeljkovicSorefMashanovich": ComponentScope(
        "flexcompute.em.material.parameter_perturbation.schema.parameter_perturbation:NedeljkovicSorefMashanovich",
        "flexcompute.em.material.parameter_perturbation.validation:validate",
        on_construction=True,
    ),
    # ``import tidy3d`` builds these, so they stay off the construction path.
    "tidy3d.components.medium.isotropic:PECMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.isotropic:PECMedium",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.isotropic:PMCMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.isotropic:PMCMedium",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.lossy_metal:LossyMetalMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.lossy_metal:LossyMetalMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    # Registered because the plan registers every moved class. The roughness models carry no
    # rules, so they stay off the construction path.
    "tidy3d.components.medium.roughness:AbstractSurfaceRoughness": None,
    "tidy3d.components.medium.roughness:HammerstadSurfaceRoughness": ComponentScope(
        "flexcompute.em.material.medium.schema.roughness:HammerstadSurfaceRoughness",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.roughness:HuraySurfaceRoughness": ComponentScope(
        "flexcompute.em.material.medium.schema.roughness:HuraySurfaceRoughness",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.roughness:SurfaceImpedanceFitterParam": ComponentScope(
        "flexcompute.em.material.medium.schema.roughness:SurfaceImpedanceFitterParam",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.anisotropic:FullyAnisotropicMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.anisotropic:FullyAnisotropicMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    # ``import tidy3d`` builds Medium2D, so it stays off the construction path.
    "tidy3d.components.medium.two_d:Medium2D": ComponentScope(
        "flexcompute.em.material.medium.schema.two_d:Medium2D",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.custom.isotropic:CustomIsotropicMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.isotropic:CustomIsotropicMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.isotropic:CustomMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.isotropic:CustomMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    # Abstract family roots with no schema: a Tidy3D subclass that misses its own registration fails,
    # and one defined elsewhere opts out.
    "tidy3d.components.medium.pole_residue:DispersiveMedium": None,
    "tidy3d.components.medium.abstract_custom:AbstractCustomMedium": None,
    "tidy3d.components.medium.custom.dispersive:CustomDispersiveMedium": None,
    "tidy3d.components.medium.perturbation:AbstractPerturbationMedium": None,
    "tidy3d.components.medium.perturbation:AbstractIsotropicPerturbationMedium": None,
    "tidy3d.components.medium.drude:Drude": ComponentScope(
        "flexcompute.em.material.medium.schema.drude:Drude",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.debye:Debye": ComponentScope(
        "flexcompute.em.material.medium.schema.debye:Debye",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.lorentz:Lorentz": ComponentScope(
        "flexcompute.em.material.medium.schema.lorentz:Lorentz",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    # ``import tidy3d`` builds Sellmeier, so it stays off the construction path.
    "tidy3d.components.medium.sellmeier:Sellmeier": ComponentScope(
        "flexcompute.em.material.medium.schema.sellmeier:Sellmeier",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.custom.dispersive:CustomPoleResidue": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.dispersive:CustomPoleResidue",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.dispersive:CustomSellmeier": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.dispersive:CustomSellmeier",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.dispersive:CustomLorentz": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.dispersive:CustomLorentz",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.dispersive:CustomDrude": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.dispersive:CustomDrude",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.dispersive:CustomDebye": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.dispersive:CustomDebye",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.anisotropic:AnisotropicMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.anisotropic:AnisotropicMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.anisotropic:AnisotropicMediumFromMedium2D": ComponentScope(
        "flexcompute.em.material.medium.schema.anisotropic:AnisotropicMediumFromMedium2D",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.anisotropic:CustomAnisotropicMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.anisotropic:CustomAnisotropicMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.custom.anisotropic:CustomAnisotropicMediumInternal": ComponentScope(
        "flexcompute.em.material.medium.schema.custom.anisotropic:CustomAnisotropicMediumInternal",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    # ``import tidy3d`` builds these, so they stay off the construction path. Their thin
    # client checks call the core rules.
    "tidy3d.components.medium.isotropic:Medium": ComponentScope(
        "flexcompute.em.material.medium.schema.isotropic:Medium",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.pole_residue:PoleResidue": ComponentScope(
        "flexcompute.em.material.medium.schema.pole_residue:PoleResidue",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.perturbation:PerturbationMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.perturbation:PerturbationMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.perturbation:PerturbationPoleResidue": ComponentScope(
        "flexcompute.em.material.medium.schema.perturbation:PerturbationPoleResidue",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.medium.perturbation:PerturbationAnisotropicMedium": ComponentScope(
        "flexcompute.em.material.medium.schema.perturbation:PerturbationAnisotropicMedium",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    # The reference is no medium, and the binding rule runs when it is built. The payload carries
    # no rule of its own.
    "tidy3d.components.medium.protected:ProtectedMediumEncryptedPayload": ComponentScope(
        "flexcompute.em.material.medium.schema.protected:ProtectedMediumEncryptedPayload",
        "flexcompute.em.material.medium.validation:validate",
    ),
    "tidy3d.components.medium.protected:ProtectedOpticalMediumRef": ComponentScope(
        "flexcompute.em.material.medium.schema.protected:ProtectedOpticalMediumRef",
        "flexcompute.em.material.medium.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.time_modulation:SpaceModulation": ComponentScope(
        "flexcompute.em.material.time_modulation.schema.time_modulation:SpaceModulation",
        "flexcompute.em.material.time_modulation.validation:validate",
    ),
    "tidy3d.components.time_modulation:ModulationSpec": ComponentScope(
        "flexcompute.em.material.time_modulation.schema.time_modulation:ModulationSpec",
        "flexcompute.em.material.time_modulation.validation:validate",
        on_construction=True,
    ),
    # tcad
    "tidy3d.components.tcad.grid:_GridRefinementLineBase": None,
    "tidy3d.components.tcad.grid:_GridRefinementRegionBase": None,
    "tidy3d.components.tcad.mobility:_HighFieldDependenceBase": None,
    "tidy3d.components.tcad.mobility:CanaliFieldDependence": ComponentScope(
        "flexcompute.tcad.schema.mobility:CanaliFieldDependence",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.mobility:TransferredElectronFieldDependence": ComponentScope(
        "flexcompute.tcad.schema.mobility:TransferredElectronFieldDependence",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.mobility:LombardiSurfaceDependence": ComponentScope(
        "flexcompute.tcad.schema.mobility:LombardiSurfaceDependence",
        "flexcompute.tcad.validation:validate",
    ),
    "tidy3d.components.tcad.mobility:MasettiMobility": ComponentScope(
        "flexcompute.tcad.schema.mobility:MasettiMobility",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.ionization:PearsonBardeenIonization": ComponentScope(
        "flexcompute.tcad.schema.ionization:PearsonBardeenIonization",
        "flexcompute.tcad.validation:validate",
    ),
    "tidy3d.components.tcad.ionization:AltermattSchenkIonization": ComponentScope(
        "flexcompute.tcad.schema.ionization:AltermattSchenkIonization",
        "flexcompute.tcad.validation:validate",
    ),
    "tidy3d.components.tcad.ionization:IonizationSite": ComponentScope(
        "flexcompute.tcad.schema.ionization:IonizationSite",
        "flexcompute.tcad.validation:validate",
    ),
    "tidy3d.components.tcad.ionization:MultiSiteIonization": ComponentScope(
        "flexcompute.tcad.schema.ionization:MultiSiteIonization",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.mobility:CaugheyThomasMobility": ComponentScope(
        "flexcompute.tcad.schema.mobility:CaugheyThomasMobility",
        "flexcompute.tcad.validation:validate",
    ),
    "tidy3d.components.tcad.mobility:AlloyMobility": ComponentScope(
        "flexcompute.tcad.schema.mobility:AlloyMobility",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.generation_recombination:FossumCarrierLifetime": ComponentScope(
        "flexcompute.tcad.schema.generation_recombination:FossumCarrierLifetime",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.generation_recombination:HurkxTrapAssistedTunneling": ComponentScope(
        "flexcompute.tcad.schema.generation_recombination:HurkxTrapAssistedTunneling",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.generation_recombination:SurfaceShockleyReedHallRecombination": ComponentScope(
        "flexcompute.tcad.schema.generation_recombination:SurfaceShockleyReedHallRecombination",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.generation_recombination:HeterojunctionCaptureSide": ComponentScope(
        "flexcompute.tcad.schema.generation_recombination:HeterojunctionCaptureSide",
        "flexcompute.tcad.validation:validate",
    ),
    "tidy3d.components.tcad.generation_recombination:HeterojunctionSurfaceShockleyReedHallRecombination": ComponentScope(
        "flexcompute.tcad.schema.generation_recombination:HeterojunctionSurfaceShockleyReedHallRecombination",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.generation_recombination:DistributedGeneration": ComponentScope(
        "flexcompute.tcad.schema.generation_recombination:DistributedGeneration",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.boundary.heat:ThermalContactResistance": ComponentScope(
        "flexcompute.tcad.schema.boundary:ThermalContactResistance",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.monitors.mesh:VolumeMeshMonitor": ComponentScope(
        "flexcompute.tcad.schema.monitor:VolumeMeshMonitor",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.source.abstract:StructureBasedHeatChargeSource": None,
    "tidy3d.components.tcad.source.heat:HeatSource": ComponentScope(
        "flexcompute.tcad.schema.source:HeatSource",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.source.heat:UniformHeatSource": ComponentScope(
        "flexcompute.tcad.schema.source:UniformHeatSource",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.grid:GridRefinementLine": ComponentScope(
        "flexcompute.tcad.schema.grid:GridRefinementLine",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.grid:RelativeGridRefinementLine": ComponentScope(
        "flexcompute.tcad.schema.grid:RelativeGridRefinementLine",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.grid:GridRefinementRegion": ComponentScope(
        "flexcompute.tcad.schema.grid:GridRefinementRegion",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.grid:RelativeGridRefinementRegion": ComponentScope(
        "flexcompute.tcad.schema.grid:RelativeGridRefinementRegion",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.grid:DistanceUnstructuredGrid": ComponentScope(
        "flexcompute.tcad.schema.grid:DistanceUnstructuredGrid",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.grid:AutoUnstructuredGrid": ComponentScope(
        "flexcompute.tcad.schema.grid:AutoUnstructuredGrid",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    # invdes: the family translates, but only the random spec validates on construction. The custom
    # spec keeps client validators (see there) and the uniform spec has none.
    "tidy3d.plugins.invdes.initialization:AbstractInitializationSpec": None,
    "tidy3d.plugins.invdes.initialization:RandomInitializationSpec": ComponentScope(
        "flexcompute.em.invdes.schema.initialization:RandomInitializationSpec",
        "flexcompute.em.invdes.validation:validate_initialization",
        on_construction=True,
    ),
    "tidy3d.plugins.invdes.initialization:UniformInitializationSpec": ComponentScope(
        "flexcompute.em.invdes.schema.initialization:UniformInitializationSpec",
        "flexcompute.em.invdes.validation:validate_initialization",
    ),
    "tidy3d.plugins.invdes.initialization:CustomInitializationSpec": ComponentScope(
        "flexcompute.em.invdes.schema.initialization:CustomInitializationSpec",
        "flexcompute.em.invdes.validation:validate_initialization",
    ),
    "tidy3d.plugins.invdes.region:DesignRegion": None,
    "tidy3d.plugins.invdes.region:TopologyDesignRegion": ComponentScope(
        "flexcompute.em.invdes.schema.region:TopologyDesignRegion",
        "flexcompute.em.invdes.validation:validate_region",
    ),
    "tidy3d.plugins.invdes.design:AbstractInverseDesign": None,
    "tidy3d.plugins.invdes.design:InverseDesign": ComponentScope(
        "flexcompute.em.invdes.schema.design:InverseDesign",
        "flexcompute.em.invdes.validation:validate_design",
    ),
    "tidy3d.plugins.invdes.design:InverseDesignMulti": ComponentScope(
        "flexcompute.em.invdes.schema.design:InverseDesignMulti",
        "flexcompute.em.invdes.validation:validate_design",
        on_construction=True,
    ),
    # monitor
    "tidy3d.components.apodization:ApodizationSpec": ComponentScope(
        "flexcompute.em.apodization.schema:ApodizationSpec",
        "flexcompute.em.apodization.validation:validate",
    ),
    "tidy3d.components.monitor:SurfaceIntegrationMonitor": None,
    "tidy3d.components.monitor:AbstractFluxMonitor": None,
    "tidy3d.components.monitor:AbstractFieldProjectionMonitor": None,
    "tidy3d.components.monitor:AbstractSurfaceMonitor": None,
    "tidy3d.components.monitor:TimeMonitor": None,
    "tidy3d.components.monitor:FluxMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FluxMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FluxTimeMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FluxTimeMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldTimeMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldTimeMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldStructureTimeMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldStructureTimeMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:AuxFieldTimeMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:AuxFieldTimeMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:ModeTimeMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:ModeTimeMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:AbstractThermalPropertyModel": None,
    "tidy3d.components.material.tcad.heat:PowerLawConductivity": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:PowerLawConductivity",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:PolynomialConductivity": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:PolynomialConductivity",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:InversePolynomialConductivity": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:InversePolynomialConductivity",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:PowerLawHeatCapacity": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:PowerLawHeatCapacity",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:PolynomialHeatCapacity": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:PolynomialHeatCapacity",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:SolidMedium": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:SolidMedium",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.material.tcad.heat:SolidSpec": ComponentScope(
        "flexcompute.tcad.schema.heat_medium:SolidSpec",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.doping:AbstractDopingBox": None,
    "tidy3d.components.tcad.doping:ConstantDoping": ComponentScope(
        "flexcompute.tcad.schema.doping:ConstantDoping",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.doping:ProtectedDopingRef": ComponentScope(
        "flexcompute.tcad.schema.doping:ProtectedDopingRef",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.doping:GaussianDoping": ComponentScope(
        "flexcompute.tcad.schema.doping:GaussianDoping",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.doping:CustomDoping": ComponentScope(
        "flexcompute.tcad.schema.doping:CustomDoping",
        "flexcompute.tcad.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldProjectionAngleMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldProjectionAngleMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldProjectionCartesianMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldProjectionCartesianMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldProjectionKSpaceMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldProjectionKSpaceMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:DirectivityMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:DirectivityMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:DiffractionMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:DiffractionMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldProjectionSurface": ComponentScope(
        "flexcompute.em.monitor.schema:FieldProjectionSurface",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:SurfaceFieldMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:SurfaceFieldMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:SurfaceFieldStructureMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:SurfaceFieldStructureMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:SurfaceFieldTimeMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:SurfaceFieldTimeMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    # grid: layer refinement
    "tidy3d.components.grid.grid_spec.refinement.model:LayerRefinementSpec": ComponentScope(
        "flexcompute.em.grid.schema.grid_spec.refinement.model:LayerRefinementSpec",
        "flexcompute.em.grid.validation:validate",
        on_construction=True,
    ),
    # grid: specs. Their public queries forward to core through these.
    "tidy3d.components.grid.grid_spec.grid_1d.base:GridSpec1d": None,
    "tidy3d.components.grid.grid_spec.grid_1d.auto:AbstractAutoGrid": None,
    "tidy3d.components.grid.mesher:Mesher": None,
    "tidy3d.components.grid.grid_spec.spec.model:GridSpec": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid_spec.spec.model:GridSpec",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid_spec.grid_1d.manual:UniformGrid": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid_spec.grid_1d.manual:UniformGrid",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid_spec.grid_1d.manual:CustomGrid": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid_spec.grid_1d.manual:CustomGrid",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid_spec.grid_1d.manual:CustomGridBoundaries": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid_spec.grid_1d.manual:CustomGridBoundaries",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid_spec.grid_1d.auto:AutoGrid": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid_spec.grid_1d.auto:AutoGrid",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid_spec.grid_1d.auto:QuasiUniformGrid": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid_spec.grid_1d.auto:QuasiUniformGrid",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.mesher:GradedMesher": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.mesher:GradedMesher",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.corner_finder:CornerFinderSpec": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.corner_finder:CornerFinderSpec",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid_spec.refinement.grid_refinement:GridRefinement": ComponentScope(
        "flexcompute.em.grid.schema.grid_spec.refinement.grid_refinement:GridRefinement",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.snapping:SnappingSpec": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.snapping:SnappingSpec",
        "flexcompute.em.grid.validation:validate",
    ),
    # grid: the grid core builds comes back to the client through these.
    "tidy3d.components.grid.grid:Coords": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid:Coords",
        "flexcompute.em.grid.validation:validate",
    ),
    "tidy3d.components.grid.grid:Grid": ComponentScope(
        "flexcompute.em.schema.tidy3d.components.grid.grid:Grid",
        "flexcompute.em.grid.validation:validate",
    ),
    # rf: lumped elements
    "tidy3d.components.lumped_element:LumpedElement": None,
    "tidy3d.components.lumped_element:_AdmittanceFitter": None,
    "tidy3d.components.lumped_element:LumpedResistor": ComponentScope(
        "flexcompute.em.lumped_element.schema:LumpedResistor",
        "flexcompute.em.lumped_element.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.lumped_element:CoaxialLumpedResistor": ComponentScope(
        "flexcompute.em.lumped_element.schema:CoaxialLumpedResistor",
        "flexcompute.em.lumped_element.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.lumped_element:LinearLumpedElement": ComponentScope(
        "flexcompute.em.lumped_element.schema:LinearLumpedElement",
        "flexcompute.em.lumped_element.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.lumped_element:RLCNetwork": ComponentScope(
        "flexcompute.em.lumped_element.schema:RLCNetwork",
        "flexcompute.em.lumped_element.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.lumped_element:AdmittanceNetwork": ComponentScope(
        "flexcompute.em.lumped_element.schema:AdmittanceNetwork",
        "flexcompute.em.lumped_element.validation:validate",
    ),
    "tidy3d.components.lumped_element:CircuitImpedanceModel": ComponentScope(
        "flexcompute.em.lumped_element.schema:CircuitImpedanceModel",
        "flexcompute.em.lumped_element.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.lumped_element:LumpedCircuitComponent": ComponentScope(
        "flexcompute.em.lumped_element.schema:LumpedCircuitComponent",
        "flexcompute.em.lumped_element.validation:validate",
        on_construction=True,
    ),
    # frequency-extrapolation; FlexRF's subclass translates through the abstract class
    "tidy3d.components.frequency_extrapolation:AbstractLowFrequencySmoothingSpec": ComponentScope(
        "flexcompute.em.frequency_extrapolation.schema:AbstractLowFrequencySmoothingSpec",
        "flexcompute.em.frequency_extrapolation.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.frequency_extrapolation:LowFrequencySmoothingSpec": ComponentScope(
        "flexcompute.em.frequency_extrapolation.schema:LowFrequencySmoothingSpec",
        "flexcompute.em.frequency_extrapolation.validation:validate",
        on_construction=True,
    ),
    # scene: transformation and structure
    "tidy3d.components.transformation:AbstractRotation": None,
    "tidy3d.components.transformation:AbstractReflection": None,
    "tidy3d.components.transformation:RotationAroundAxis": ComponentScope(
        "flexcompute.em.transformation.schema:RotationAroundAxis",
        "flexcompute.em.transformation.validation:validate",
    ),
    "tidy3d.components.transformation:ReflectionFromPlane": ComponentScope(
        "flexcompute.em.transformation.schema:ReflectionFromPlane",
        "flexcompute.em.transformation.validation:validate",
    ),
    # rf: path integrals and impedance
    "tidy3d.components.microwave.path_integrals.specs.base:AbstractAxesRH": None,
    "tidy3d.components.microwave.path_integrals.specs.impedance:AbstractImpedanceSpec": None,
    "tidy3d.components.microwave.path_integrals.mode_plane_analyzer:ModePlaneAnalyzer": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.mode_plane_analyzer:ModePlaneAnalyzer",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.base:AxisAlignedPathIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.base:AxisAlignedPathIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.base:Custom2DPathIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.base:Custom2DPathIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.voltage:AxisAlignedVoltageIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.voltage:AxisAlignedVoltageIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.voltage:Custom2DVoltageIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.voltage:Custom2DVoltageIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.current:AxisAlignedCurrentIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.current:AxisAlignedCurrentIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.current:Custom2DCurrentIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.current:Custom2DCurrentIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.current:CompositeCurrentIntegralSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.current:CompositeCurrentIntegralSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.impedance:AutoImpedanceSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.impedance:AutoImpedanceSpec",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.specs.impedance:CustomImpedanceSpec": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.specs.impedance:CustomImpedanceSpec",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.path_integrals.integrals.base:AxisAlignedPathIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.base:AxisAlignedPathIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.integrals.base:Custom2DPathIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.base:Custom2DPathIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.integrals.voltage:AxisAlignedVoltageIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.voltage:AxisAlignedVoltageIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.integrals.voltage:Custom2DVoltageIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.voltage:Custom2DVoltageIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.integrals.current:AxisAlignedCurrentIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.current:AxisAlignedCurrentIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.integrals.current:Custom2DCurrentIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.current:Custom2DCurrentIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.path_integrals.integrals.current:CompositeCurrentIntegral": ComponentScope(
        "flexcompute.em.microwave.schema.path_integrals.integrals.current:CompositeCurrentIntegral",
        "flexcompute.em.microwave.validation:validate",
    ),
    "tidy3d.components.microwave.impedance_calculator:ImpedanceCalculator": ComponentScope(
        "flexcompute.em.microwave.schema.impedance_calculator:ImpedanceCalculator",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    # Translation is too slow for the construction path: a simulation rebuilds every
    # structure, and grid generation builds many internal overrides. ``Structure`` keeps its
    # checks in the schema; ``MeshOverrideStructure`` keeps thin checks.
    "tidy3d.components.structure:AbstractStructure": None,
    "tidy3d.components.structure:Structure": ComponentScope(
        "flexcompute.em.structure.schema:Structure",
        "flexcompute.em.structure.validation:validate",
    ),
    "tidy3d.components.structure:MeshOverrideStructure": ComponentScope(
        "flexcompute.em.structure.schema:MeshOverrideStructure",
        "flexcompute.em.structure.validation:validate",
    ),
    # A simulation builds its scene on demand, so ``Scene`` stays off the construction path and
    # keeps thin checks. Registered for the simulation scopes that will run its rules.
    "tidy3d.components.scene:Scene": ComponentScope(
        "flexcompute.em.scene.schema:Scene",
        "flexcompute.em.scene.validation:validate",
    ),
    # source
    "tidy3d.components.source.current:UniformCurrentSource": ComponentScope(
        "flexcompute.em.source.schema.current:UniformCurrentSource",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.current:PointDipole": ComponentScope(
        "flexcompute.em.source.schema.current:PointDipole",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.current:CustomCurrentSource": ComponentScope(
        "flexcompute.em.source.schema.current:CustomCurrentSource",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:CustomFieldSource": ComponentScope(
        "flexcompute.em.source.schema.field:CustomFieldSource",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:ModeSource": ComponentScope(
        "flexcompute.em.source.schema.field:ModeSource",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:PlaneWave": ComponentScope(
        "flexcompute.em.source.schema.field:PlaneWave",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:GaussianBeam": ComponentScope(
        "flexcompute.em.source.schema.field:GaussianBeam",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:AstigmaticGaussianBeam": ComponentScope(
        "flexcompute.em.source.schema.field:AstigmaticGaussianBeam",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:ThinLensBeam": ComponentScope(
        "flexcompute.em.source.schema.field:ThinLensBeam",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.field:TFSF": ComponentScope(
        "flexcompute.em.source.schema.field:TFSF",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.time:GaussianPulse": ComponentScope(
        "flexcompute.em.source.schema.time:GaussianPulse",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.time:ContinuousWave": ComponentScope(
        "flexcompute.em.source.schema.time:ContinuousWave",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.source.time:CustomSourceTime": ComponentScope(
        "flexcompute.em.source.schema.time:CustomSourceTime",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
    ),
    # The schema rules read the pulse facts the translation computes with ``tidy3d-extras``.
    "tidy3d.components.source.time:BroadbandPulse": ComponentScope(
        "flexcompute.em.source.schema.time:BroadbandPulse",
        "flexcompute.em.source.validation:validate",
        on_construction=True,
        translator="tidy3d.em.translate.source:fill_broadband_pulse",
    ),
    # mode: ``import tidy3d`` builds ModeSortSpec, ModeInterpSpec and ChebSampling objects (the
    # EMEModeSpec default), so they stay off the construction path.
    "tidy3d.components.mode_spec:ModeSortSpec": ComponentScope(
        "flexcompute.em.mode.spec.schema:ModeSortSpec",
        "flexcompute.em.mode.spec.validation:validate",
    ),
    "tidy3d.components.mode_spec:FrequencySamplingSpec": None,
    "tidy3d.components.mode_spec:UniformSampling": ComponentScope(
        "flexcompute.em.mode.spec.schema:UniformSampling",
        "flexcompute.em.mode.spec.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.mode_spec:ChebSampling": ComponentScope(
        "flexcompute.em.mode.spec.schema:ChebSampling",
        "flexcompute.em.mode.spec.validation:validate",
    ),
    "tidy3d.components.mode_spec:CustomSampling": ComponentScope(
        "flexcompute.em.mode.spec.schema:CustomSampling",
        "flexcompute.em.mode.spec.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.mode_spec:ModeInterpSpec": ComponentScope(
        "flexcompute.em.mode.spec.schema:ModeInterpSpec",
        "flexcompute.em.mode.spec.validation:validate",
    ),
    # boundary: placement
    "tidy3d.components.bc_placement:AbstractBCPlacement": None,
    "tidy3d.components.bc_placement:StructureBoundary": ComponentScope(
        "flexcompute.em.boundary.placement.schema:StructureBoundary",
        "flexcompute.em.boundary.placement.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.bc_placement:StructureStructureInterface": ComponentScope(
        "flexcompute.em.boundary.placement.schema:StructureStructureInterface",
        "flexcompute.em.boundary.placement.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.bc_placement:MediumMediumInterface": ComponentScope(
        "flexcompute.em.boundary.placement.schema:MediumMediumInterface",
        "flexcompute.em.boundary.placement.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.bc_placement:SimulationBoundary": ComponentScope(
        "flexcompute.em.boundary.placement.schema:SimulationBoundary",
        "flexcompute.em.boundary.placement.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.bc_placement:StructureSimulationBoundary": ComponentScope(
        "flexcompute.em.boundary.placement.schema:StructureSimulationBoundary",
        "flexcompute.em.boundary.placement.validation:validate",
        on_construction=True,
    ),
    # boundary: boundary conditions
    "tidy3d.components.boundary:BoundaryEdge": None,
    "tidy3d.components.boundary:AbstractABCBoundary": None,
    "tidy3d.components.boundary:ABCBoundary": ComponentScope(
        "flexcompute.em.boundary.schema:ABCBoundary",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:BroadbandModeABCSpec": ComponentScope(
        "flexcompute.em.boundary.schema:BroadbandModeABCSpec",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:ModeABCBoundary": ComponentScope(
        "flexcompute.em.boundary.schema:ModeABCBoundary",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:InternalAbsorber": ComponentScope(
        "flexcompute.em.boundary.schema:InternalAbsorber",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    # Built at import as the default fit parameters, so off the construction path; it has no rule.
    "tidy3d.components.boundary:BroadbandModeABCFitterParam": ComponentScope(
        "flexcompute.em.boundary.schema:BroadbandModeABCFitterParam",
        "flexcompute.em.boundary.validation:validate",
    ),
    # Built at import by the BoundarySpec docstring and the default parameters, so these stay off
    # the construction path; Boundary runs its rules from a thin check.
    "tidy3d.components.boundary:Boundary": ComponentScope(
        "flexcompute.em.boundary.schema:Boundary",
        "flexcompute.em.boundary.validation:validate",
    ),
    "tidy3d.components.boundary:BoundarySpec": ComponentScope(
        "flexcompute.em.boundary.schema:BoundarySpec",
        "flexcompute.em.boundary.validation:validate",
    ),
    "tidy3d.components.boundary:PML": ComponentScope(
        "flexcompute.em.boundary.schema:PML",
        "flexcompute.em.boundary.validation:validate",
    ),
    "tidy3d.components.boundary:PECBoundary": ComponentScope(
        "flexcompute.em.boundary.schema:PECBoundary",
        "flexcompute.em.boundary.validation:validate",
    ),
    "tidy3d.components.boundary:PMLParams": ComponentScope(
        "flexcompute.em.boundary.schema:PMLParams",
        "flexcompute.em.boundary.validation:validate",
    ),
    "tidy3d.components.boundary:AbsorberParams": ComponentScope(
        "flexcompute.em.boundary.schema:AbsorberParams",
        "flexcompute.em.boundary.validation:validate",
    ),
    "tidy3d.components.boundary:Periodic": ComponentScope(
        "flexcompute.em.boundary.schema:Periodic",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:PMCBoundary": ComponentScope(
        "flexcompute.em.boundary.schema:PMCBoundary",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:BlochBoundary": ComponentScope(
        "flexcompute.em.boundary.schema:BlochBoundary",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:AbsorberSpec": ComponentScope(
        "flexcompute.em.boundary.schema:AbsorberSpec",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:StablePML": ComponentScope(
        "flexcompute.em.boundary.schema:StablePML",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.boundary:Absorber": ComponentScope(
        "flexcompute.em.boundary.schema:Absorber",
        "flexcompute.em.boundary.validation:validate",
        on_construction=True,
    ),
    # heat-charge
    "tidy3d.components.tcad.analysis.heat_simulation_type:UnsteadySpec": ComponentScope(
        "flexcompute.solver.heat_charge.schema.heat_simulation_type:UnsteadySpec",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.analysis.heat_simulation_type:UnsteadyHeatAnalysis": ComponentScope(
        "flexcompute.solver.heat_charge.schema.heat_simulation_type:UnsteadyHeatAnalysis",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.spice.analysis.ac:AbstractSSACAnalysis": None,
    # Built at import as the default `tolerance_settings`, so off the construction path; no rule.
    "tidy3d.components.spice.analysis.dc:ChargeToleranceSpec": ComponentScope(
        "flexcompute.solver.heat_charge.schema.dc:ChargeToleranceSpec",
        "flexcompute.solver.heat_charge.validation:validate",
    ),
    "tidy3d.components.spice.analysis.dc:SteadyChargeDCAnalysis": ComponentScope(
        "flexcompute.solver.heat_charge.schema.dc:SteadyChargeDCAnalysis",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.spice.analysis.dc:IsothermalSteadyChargeDCAnalysis": ComponentScope(
        "flexcompute.solver.heat_charge.schema.dc:IsothermalSteadyChargeDCAnalysis",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.spice.analysis.ac:SSACAnalysis": ComponentScope(
        "flexcompute.solver.heat_charge.schema.ac:SSACAnalysis",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.spice.analysis.ac:IsothermalSSACAnalysis": ComponentScope(
        "flexcompute.solver.heat_charge.schema.ac:IsothermalSSACAnalysis",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.simulation.heat_charge:HeatChargeSimulation": ComponentScope(
        "flexcompute.solver.heat_charge.schema.heat_charge:HeatChargeSimulation",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.tcad.simulation.heat:HeatSimulation": ComponentScope(
        "flexcompute.solver.heat_charge.schema.heat:HeatSimulation",
        "flexcompute.solver.heat_charge.validation:validate",
        on_construction=True,
    ),
    # thermal-system
    "tidy3d.components.thermal_system.simulation:ThermalSystemSimulation": ComponentScope(
        "flexcompute.solver.thermal_system.schema.thermal_system:ThermalSystemSimulation",
        "flexcompute.solver.thermal_system.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.thermal_system.grid:ThermalSystemGridSpec": ComponentScope(
        "flexcompute.solver.thermal_system.schema.grid:ThermalSystemGridSpec",
        "flexcompute.solver.thermal_system.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.thermal_system.grid:ThermalSystemAutoGrid": ComponentScope(
        "flexcompute.solver.thermal_system.schema.grid:ThermalSystemAutoGrid",
        "flexcompute.solver.thermal_system.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.thermal_system.grid:ThermalSystemMeshOverride": ComponentScope(
        "flexcompute.solver.thermal_system.schema.grid:ThermalSystemMeshOverride",
        "flexcompute.solver.thermal_system.validation:validate",
        on_construction=True,
    ),
    # eme-workflow
    "tidy3d.components.eme.simulation:EMESimulation": ComponentScope(
        "flexcompute.solver.eme.schema.simulation:EMESimulation",
        "flexcompute.solver.eme.validation:validate",
        on_construction=True,
        translator=ZERO_SIZE_AXIS_FOLD,
    ),
    # fdtd
    "tidy3d.components.simulation.model:Simulation": ComponentScope(
        "flexcompute.solver.fdtd.schema.model:Simulation",
        "flexcompute.solver.fdtd.validation:validate",
        on_construction=True,
        translator=ZERO_SIZE_AXIS_FOLD,
    ),
    # mode-workflow
    "tidy3d.components.mode.mode_solver:ModeSolver": ComponentScope(
        "flexcompute.solver.mode.schema.mode_solver:ModeSolver",
        "flexcompute.solver.mode.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.mode.simulation:ModeSimulation": ComponentScope(
        "flexcompute.solver.mode.schema.simulation:ModeSimulation",
        "flexcompute.solver.mode.validation:validate",
        on_construction=True,
        translator=ZERO_SIZE_AXIS_FOLD,
    ),
    # rf: baseband source times
    "tidy3d.components.microwave.time:BasebandSourceTime": None,
    "tidy3d.components.microwave.time:BasebandStep": ComponentScope(
        "flexcompute.em.microwave.schema.time:BasebandStep",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.time:BasebandGaussianPulse": ComponentScope(
        "flexcompute.em.microwave.schema.time:BasebandGaussianPulse",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.time:BasebandRectangularPulse": ComponentScope(
        "flexcompute.em.microwave.schema.time:BasebandRectangularPulse",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.time:BasebandCustomSourceTime": ComponentScope(
        "flexcompute.em.microwave.schema.time:BasebandCustomSourceTime",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.time:DigitalSourceTime": ComponentScope(
        "flexcompute.em.microwave.schema.time:DigitalSourceTime",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    # rf: mode specs
    "tidy3d.components.microwave.mode_spec:MicrowaveModeSpec": ComponentScope(
        "flexcompute.em.microwave.schema.mode_spec:MicrowaveModeSpec",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.mode_spec:MicrowaveTerminalModeSpec": ComponentScope(
        "flexcompute.em.microwave.schema.mode_spec:MicrowaveTerminalModeSpec",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    # rf: microwave sources
    "tidy3d.components.microwave.source:MicrowaveTerminalSource": ComponentScope(
        "flexcompute.em.microwave.schema.source:MicrowaveTerminalSource",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.microwave.source:LumpedVoltageSource": ComponentScope(
        "flexcompute.em.microwave.schema.source:LumpedVoltageSource",
        "flexcompute.em.microwave.validation:validate",
        on_construction=True,
    ),
    # shared: the field and overlap monitors whose only rule is the colocated-integration check
    "tidy3d.components.monitor:FieldMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:FieldStructureMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:FieldStructureMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:GaussianOverlapMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:GaussianOverlapMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:AstigmaticGaussianOverlapMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:AstigmaticGaussianOverlapMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
    "tidy3d.components.monitor:ThinLensOverlapMonitor": ComponentScope(
        "flexcompute.em.monitor.schema:ThinLensOverlapMonitor",
        "flexcompute.em.monitor.validation:validate",
        on_construction=True,
    ),
}

COMPONENT_ERROR_TYPES = {
    "em.eme.grid_repetitions_exceeded": "tidy3d.exceptions:SetupError",
    "em.eme.periodicity_repetitions_exceeded": "tidy3d.exceptions:SetupError",
    "em.eme.constructed_grid_cells_exceeded": "tidy3d.exceptions:SetupError",
    "em.eme.constructed_grid_modes_exceeded": "tidy3d.exceptions:SetupError",
    "em.eme.constructed_grid_boundary_count": "tidy3d.exceptions:ValidationError",
    "em.eme.constructed_grid_first_boundary_outside": "tidy3d.exceptions:ValidationError",
    "em.eme.constructed_grid_boundary_order": "tidy3d.exceptions:ValidationError",
    "em.eme.constructed_grid_last_boundary_outside": "tidy3d.exceptions:ValidationError",
    # medium
    "em.material.nonlinear.unique_models": "tidy3d.exceptions:ValidationError",
    "em.material.nonlinear.consistent_n0": "tidy3d.exceptions:SetupError",
    "em.material.nonlinear.max_num_iters": "tidy3d.exceptions:ValidationError",
    "em.material.nonlinear.max_numiters": "tidy3d.exceptions:ValidationError",
    "em.material.medium.anisotropic_component_nonlinear": "tidy3d.exceptions:ValidationError",
    "em.material.medium.two_d_component_nonlinear": "tidy3d.exceptions:ValidationError",
    "em.material.medium.nonlinear_numiters_deprecated": "tidy3d.exceptions:ValidationError",
    "em.material.medium.modulation_and_nonlinear": "tidy3d.exceptions:ValidationError",
    "em.material.medium.two_d_component_modulation": "tidy3d.exceptions:ValidationError",
    "em.material.nonlinear.medium_time_modulated": "tidy3d.exceptions:ValidationError",
    "em.material.nonlinear.medium_anisotropic": "tidy3d.exceptions:ValidationError",
    "em.material.nonlinear.medium_class": "tidy3d.exceptions:ValidationError",
    "em.material.nonlinear.two_photon_absorption_passive": "tidy3d.exceptions:ValidationError",
    "em.material.medium.anisotropic_permittivity_symmetric": "tidy3d.exceptions:ValidationError",
    "em.material.medium.anisotropic_permittivity_ge_one": "tidy3d.exceptions:ValidationError",
    "em.material.medium.modulation_spec_unsupported": "tidy3d.exceptions:ValidationError",
    "em.material.medium.nonfinite_frequency_range": "tidy3d.exceptions:ValidationError",
    "em.material.medium.nonpositive_frequency_range": "tidy3d.exceptions:ValidationError",
    "em.material.medium.anisotropic_surface_lossy_metal_component": "tidy3d.exceptions:ValidationError",
    "em.material.medium.custom_anisotropic_component_not_isotropic": "tidy3d.exceptions:SetupError",
    "em.material.medium.perturbation_shape_mismatch": "tidy3d.exceptions:SetupError",
    "em.material.medium.perturbation_complex": "tidy3d.exceptions:SetupError",
    "em.material.medium.permittivity_component_single_frequency": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_isotropic_permittivity_real": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_isotropic_permittivity_ge_one": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_isotropic_conductivity_real": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_isotropic_conductivity_coordinates": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_isotropic_passive_conductivity_nonnegative": "tidy3d.exceptions:ValidationError",
    "em.material.medium.custom_eps_inf_real": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_eps_inf_nonnegative": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_coeffs_coordinates": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_coeffs_real": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_lorentz_delta_nonnegative": "tidy3d.exceptions:ValidationError",
    "em.material.medium.custom_debye_tau_minimum": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_sellmeier_coordinates": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_sellmeier_real": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_sellmeier_c_positive": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_sellmeier_c_near_zero": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_lorentz_delta_ordering": "tidy3d.exceptions:SetupError",
    "em.material.medium.custom_passive_delta_epsilon_nonnegative": "tidy3d.exceptions:ValidationError",
    "em.material.medium.custom_passive_sellmeier_b_nonnegative": "tidy3d.exceptions:ValidationError",
    "em.material.medium.pole_residue_causal": "tidy3d.exceptions:SetupError",
    "em.material.medium.pole_a_too_large": "tidy3d.exceptions:ValidationError",
    "em.material.medium.pole_c_too_large": "tidy3d.exceptions:ValidationError",
    "em.material.medium.lorentz_f_delta_distinct": "tidy3d.exceptions:SetupError",
    "em.material.medium.protected_payload_binding": "tidy3d.exceptions:ValidationError",
    # tcad
    "tcad.refinement_line_infinite_point": "tidy3d.exceptions:ValidationError",
    # invdes
    "em.invdes.initialization_bound_order": "tidy3d.exceptions:ValidationError",
    "em.invdes.multi_mirror_symmetry": "tidy3d.exceptions:ValidationError",
    # monitor
    "em.monitor.window_size_for_surface": "tidy3d.exceptions:ValidationError",
    "em.monitor.exclude_surfaces_on_surface": "tidy3d.exceptions:SetupError",
    "em.monitor.stop_before_start": "tidy3d.exceptions:SetupError",
    "tcad.doping_box_requires_3d": "tidy3d.exceptions:SetupError",
    "tcad.protected_payload_binding": "tidy3d.exceptions:ValidationError",
    "tcad.nonfinite_thermal_resistance": "builtins:ValueError",
    "tcad.volume_mesh_monitor_at_least_2d": "builtins:ValueError",
    "tcad.heat_charge_source_requires_structure": "tidy3d.exceptions:SetupError",
    # frequency-extrapolation
    "em.frequency_extrapolation.empty_monitors": "builtins:ValueError",
    # rf: path integrals and impedance
    "em.microwave.missing_integrals": "tidy3d.exceptions:ValidationError",
    # scene: structure
    "em.structure.non_finite_min_steps_per_size": "builtins:ValueError",
    # scene: media
    "em.scene.too_many_mediums": "tidy3d.exceptions:SetupError",
    "em.scene.too_many_structures_per_medium": "tidy3d.exceptions:SetupError",
    # source
    "em.source.too_few_time_coords": "tidy3d.exceptions:ValidationError",
    "em.source.non_increasing_time_coords": "tidy3d.exceptions:ValidationError",
    "em.source.nan_dataset": "tidy3d.exceptions:ValidationError",
    "em.source.duplicate_dataset_coords": "tidy3d.exceptions:DataError",
    "em.source.non_positive_freq_range": "tidy3d.exceptions:ValidationError",
    "em.source.unordered_freq_range": "tidy3d.exceptions:ValidationError",
    # mode
    "em.mode.spec.custom_sampling_min_points": "tidy3d.exceptions:ValidationError",
    "em.mode.spec.custom_sampling_sorted": "tidy3d.exceptions:ValidationError",
    # boundary: placement
    "em.boundary.placement.duplicate_structure": "tidy3d.exceptions:SetupError",
    "em.boundary.placement.duplicate_medium": "tidy3d.exceptions:SetupError",
    # boundary: boundary conditions
    "em.boundary.frequency_range_order": "tidy3d.exceptions:ValidationError",
    "em.boundary.mode_abc_plane_not_planar": "tidy3d.exceptions:ValidationError",
    "em.boundary.internal_absorber_permittivity": "tidy3d.exceptions:ValidationError",
    # heat-charge
    "solver.heat_charge.ssac_freqs_empty": "builtins:ValueError",
    "solver.heat_charge.ssac_freqs_infinite": "builtins:ValueError",
    "solver.heat_charge.ssac_freqs_negative": "builtins:ValueError",
    "solver.heat_charge.zero_dim_domain": "tidy3d.exceptions:SetupError",
    "solver.heat_charge.structure_zero_size": "tidy3d.exceptions:SetupError",
    "solver.heat_charge.polyslab_arc_segments": "tidy3d.exceptions:SetupError",
    # thermal-system: the same exception type as the matching HeatChargeSimulation check
    "solver.thermal_system.zero_dims": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.infinite_domain": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.symmetry_not_supported": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.grid_axis_missing": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.layer_boundary_outside_domain": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.custom_boundaries_do_not_span_domain": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.unsupported_boundary_condition": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.natural_convection_not_supported": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.emissivity_not_supported": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.bc_on_zero_axis": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.unknown_structure": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.unknown_medium": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.invalid_background_medium": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.temperature_dependent_property": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.rotated_conductivity": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.advection_not_supported": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.non_finite_source_rate": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.non_finite_value": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.complex_source_rate": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.spatial_rate_bounds": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.extruded_source_rate": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.extruded_initial_temperature": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.no_layer_boundaries": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.layer_boundaries_not_increasing": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.layer_grid_spec_count": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.auto_grid_steps": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.auto_grid_max_scale": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.auto_grid_dl_min": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.override_without_size": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.override_size_not_finite": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.override_steps": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.override_outside_domain": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.override_flat_along_width": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.override_on_manual_grid": "tidy3d.exceptions:SetupError",
    "solver.thermal_system.snapping_point_outside_domain": "tidy3d.exceptions:SetupError",
    # eme-workflow
    "solver.eme.duplicate_freqs": "tidy3d.exceptions:SetupError",
    "solver.eme.non_reciprocal_medium": "tidy3d.exceptions:SetupError",
    # eme-workflow: the checks before an upload
    "solver.eme.too_many_sweep_points": "tidy3d.exceptions:SetupError",
    "solver.eme.too_many_freqs": "tidy3d.exceptions:SetupError",
    "solver.eme.too_many_sampling_points": "tidy3d.exceptions:SetupError",
    "solver.eme.monitor_storage_exceeded": "tidy3d.exceptions:SetupError",
    "solver.eme.internal_monitor_storage_exceeded": "tidy3d.exceptions:SetupError",
    "solver.eme.mode_plane_too_large": "tidy3d.exceptions:SetupError",
    # fdtd
    "solver.fdtd.auto_grid_wavelength_undefined": "tidy3d.exceptions:SetupError",
    "solver.fdtd.custom_dataset_missing": "tidy3d.exceptions:SetupError",
    "solver.fdtd.finalized_simulation_invalid": "tidy3d.exceptions:Tidy3dError",
    "solver.fdtd.incompatible_material_intersection": "tidy3d.exceptions:ValidationError",
    "solver.fdtd.lumped_element_grid_too_coarse": "tidy3d.exceptions:SetupError",
    "solver.fdtd.microwave_auto_impedance_setup": "tidy3d.exceptions:SetupError",
    "solver.fdtd.mode_object_too_few_cells": "tidy3d.exceptions:SetupError",
    "solver.fdtd.monitors_storage_too_large": "tidy3d.exceptions:SetupError",
    "solver.fdtd.no_sources": "tidy3d.exceptions:SetupError",
    "solver.fdtd.tfsf_sidewall_media_differ": "tidy3d.exceptions:SetupError",
    "solver.fdtd.tfsf_sidewall_unsupported_medium": "tidy3d.exceptions:SetupError",
    "solver.fdtd.time_monitor_too_many_steps": "tidy3d.exceptions:SetupError",
    "solver.fdtd.too_many_cells": "tidy3d.exceptions:SetupError",
    "solver.fdtd.too_many_cells_times_steps": "tidy3d.exceptions:SetupError",
    "solver.fdtd.too_many_sources": "tidy3d.exceptions:SetupError",
    "solver.fdtd.too_many_time_steps": "tidy3d.exceptions:SetupError",
    # mode-workflow
    "solver.mode.angle_rotation_unsupported_medium": "tidy3d.exceptions:SetupError",
    "solver.mode.angle_rotation_structure_failed": "tidy3d.exceptions:SetupError",
    "solver.mode.modes_storage_exceeded": "tidy3d.exceptions:SetupError",
    "solver.mode.auto_impedance_setup": "tidy3d.exceptions:SetupError",
    # geometry: the scope checks the fields the geometry classes once checked themselves, and
    # raises each error as their field check did
    "geometry.center_infinite": "tidy3d.exceptions:ValidationError",
    "geometry.radius_infinite": "tidy3d.exceptions:ValidationError",
    "geometry.sidewall_angle_out_of_range": "tidy3d.exceptions:ValidationError",
    "geometry.polyslab.slab_bounds_order": "tidy3d.exceptions:SetupError",
    "geometry.polyslab.vertices_shape": "tidy3d.exceptions:SetupError",
    "geometry.transform.singular": "tidy3d.exceptions:ValidationError",
    "geometry.transform.projective": "tidy3d.exceptions:AdjointError",
    "geometry.array.transform_translates": "tidy3d.exceptions:ValidationError",
    # geometry: the scope reports an unbounded geometry that a Transformed or GeometryArray places
    "geometry.unbounded_geometry": "tidy3d.exceptions:ValidationError",
    # rf: baseband source times
    "em.microwave.no_transition": "tidy3d.exceptions:SetupError",
    "em.microwave.invalid_bits": "tidy3d.exceptions:ValidationError",
    "em.microwave.no_high_bit": "tidy3d.exceptions:ValidationError",
    # shared
    "em.monitor.colocated_integration": "tidy3d.exceptions:ValidationError",
    "em.monitor.freqs_empty": "tidy3d.exceptions:ValidationError",
    "em.monitor.freqs_min": "tidy3d.exceptions:ValidationError",
    "em.geometry.size_not_planar": "tidy3d.exceptions:ValidationError",
}

# Warnings that Tidy3D logs once per session, as their client checks did.
COMPONENT_WARNINGS_LOGGED_ONCE = frozenset(
    {
        "solver.fdtd.fixed_angle_tfsf_normal_incidence",
        "solver.fdtd.fixed_angle_tfsf_long_run_time",
    }
)

# Warnings that Tidy3D logs in one block per run of consecutive ones, the first in full and the
# rest counted, as their client checks did.
COMPONENT_WARNINGS_CONSOLIDATED = frozenset(
    {
        "em.scene.structure_outside_domain",
        "em.scene.structure_at_domain_edge",
    }
)


def resolve(path: str) -> Any:
    """Resolve a ``module:attribute`` path lazily."""

    module_name, attr = path.split(":", 1)
    return getattr(import_module(module_name), attr)
