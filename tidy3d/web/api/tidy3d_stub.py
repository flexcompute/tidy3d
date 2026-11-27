"""Stub for webapi"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel

from tidy3d import log
from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.data.monitor_data import ModeSolverData
from tidy3d.components.data.sim_data import SimulationData
from tidy3d.components.eme.simulation import EMESimulation
from tidy3d.components.microwave.data.monitor_data import MicrowaveModeSolverData
from tidy3d.components.mode.data.sim_data import ModeSimulationData
from tidy3d.components.mode.simulation import ModeSimulation
from tidy3d.components.simulation import Simulation
from tidy3d.components.tcad.mesher import VolumeMesher
from tidy3d.components.tcad.simulation.heat import HeatSimulation
from tidy3d.components.tcad.simulation.heat_charge import HeatChargeSimulation
from tidy3d.components.thermal_system.simulation import ThermalSystemSimulation
from tidy3d.components.types.workflow import WorkflowDataType
from tidy3d.plugins.mode.mode_solver import ModeSolver
from tidy3d.plugins.smatrix.component_modelers.modal import ModalComponentModeler
from tidy3d.plugins.smatrix.data.modal import ModalComponentModelerData
from tidy3d.web.api.workflow_model import (
    WorkflowOperationInput,
    most_specific_entry,
    product_model_class_of_file,
    product_task_type_of,
)
from tidy3d.web.core.stub import TaskStub, TaskStubData
from tidy3d.web.core.types import TaskType

if TYPE_CHECKING:
    from collections.abc import Callable
    from os import PathLike

    from tidy3d.components.types.workflow import WorkflowOperationType

TYPE_MAP: dict[type, TaskType] = {
    Simulation: TaskType.FDTD,
    ModeSolver: TaskType.MODE_SOLVER,
    HeatSimulation: TaskType.HEAT,
    HeatChargeSimulation: TaskType.HEAT_CHARGE,
    EMESimulation: TaskType.EME,
    ModeSimulation: TaskType.MODE,
    VolumeMesher: TaskType.VOLUME_MESH,
    ModalComponentModeler: TaskType.MODAL_CM,
    ThermalSystemSimulation: TaskType.THERMAL_SYSTEM,
}


def task_type_name_of(simulation: WorkflowOperationType) -> str:
    """Return the task type of ``simulation``: the active product's table first, then ``TYPE_MAP``."""
    product_task_type = product_task_type_of(type(simulation))
    if product_task_type is not None:
        return product_task_type
    task_type = most_specific_entry(TYPE_MAP, type(simulation))
    if task_type is not None:
        return task_type.name
    raise TypeError(f"Could not find task type for: {type(simulation).__name__}")


class Tidy3dStub(BaseModel, TaskStub):
    simulation: WorkflowOperationInput

    @classmethod
    def from_file(cls, file_path: PathLike) -> WorkflowOperationType:
        """Loads a ``WorkflowOperationType`` instance from .yaml, .json, or .hdf5 file.

        Parameters
        ----------
        file_path : PathLike
            Full path to the .yaml or .json or .hdf5 file to load the
            ``WorkflowOperationType`` from.

        Returns
        -------
        WorkflowOperationType
            An instance of the component class calling ``load``.
        """
        loader = product_model_class_of_file(file_path) or Tidy3dBaseModel
        return loader.from_file(file_path)

    def to_file(
        self,
        file_path: PathLike,
    ) -> None:
        """Exports ``WorkflowOperationType`` instance to .yaml, .json, or .hdf5 file

        Parameters
        ----------
        file_path : PathLike
            Full path to the .yaml or .json or .hdf5 file to save the ``WorkflowOperationType`` to.
        """
        self.simulation.to_file(file_path)

    def to_hdf5_gz(self, fname: PathLike) -> None:
        """Exports ``WorkflowOperationType`` instance to .hdf5.gz file.

        Parameters
        ----------
        fname : PathLike
            Full path to the .hdf5.gz file to save the ``WorkflowOperationType`` to.
        """

        self.simulation.to_hdf5_gz(fname)

    def get_type(self) -> str:
        """Get simulation instance type.

        Returns
        -------
        :class:`TaskType`
            An instance Type of the component class calling ``load``.
        """
        return task_type_name_of(self.simulation)

    def validate_pre_upload(self, source_required: bool) -> None:
        """Perform some pre-checks on instances of component"""
        if isinstance(self.simulation, Simulation):
            self.simulation.validate_pre_upload(source_required)
        else:
            self.simulation.validate_pre_upload()

    def get_default_task_name(self) -> str:
        """
        Generate a default task name based on the simulation type and
        the current date and time.

        The name is composed of the simulation type and a human-readable timestamp in the format ``YYYY-MM-DD_HH-MM-SS``

        Example
        -------
        >>> stub.get_default_task_name() # doctest: +SKIP
        'fdtd_2025-09-16_14-30-55'

        Returns
        -------
        str
            Default task name, e.g. ``"fdtd_2025-09-16_14-30-55"``.
        """
        sim_type = self.get_type().lower()
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        return f"{sim_type}_{timestamp}"


class Tidy3dStubData(BaseModel, TaskStubData):
    """"""

    data: WorkflowDataType

    @classmethod
    def from_file(
        cls, file_path: PathLike, lazy: bool = False, on_load: Callable | None = None
    ) -> WorkflowDataType:
        """Loads a ``WorkflowDataType`` instance from .yaml, .json, or .hdf5 file.

        Parameters
        ----------
        file_path : PathLike
            Full path to the .yaml or .json or .hdf5 file to load the ``WorkflowDataType`` instance
            from.
        lazy : bool = False
            Whether to load the actual data (``lazy=False``) or return a proxy that loads
            the data when accessed (``lazy=True``).
        on_load : Callable | None = None
            Callback function executed once the model is fully materialized.
            Only used if ``lazy=True``. The callback is invoked with the loaded
            instance as its sole argument, enabling post-processing such as
            validation, logging, or warnings checks.

        Returns
        -------
        ``WorkflowDataType`` instance
            An instance of the component class calling ``load``.
        """
        return Tidy3dBaseModel.from_file(file_path, lazy=lazy, on_load=on_load)

    def to_file(self, file_path: PathLike) -> None:
        """Exports ``WorkflowDataType`` instance
        to .yaml, .json, or .hdf5 file

        Parameters
        ----------
        file_path : PathLike
            Full path to the .yaml or .json or .hdf5 file to save the ``WorkflowDataType`` instance to.
        """
        self.data.to_file(file_path)

    @classmethod
    def postprocess(cls, file_path: PathLike, lazy: bool = True) -> WorkflowDataType:
        """Load .yaml, .json, or .hdf5 file to
        ``WorkflowDataType`` instance.

        A product client reads the file with its own class when the file's type tag is one it
        names on its identity. Such a load is eager: a lazy proxy resolves its class through
        Tidy3D's registry, which names the Tidy3D class for that tag.

        Parameters
        ----------
        file_path : PathLike
            Full path to the .yaml or .json or .hdf5 file to save the ``WorkflowDataType`` instance to.
        lazy : bool = False
            Whether to load the actual data (``lazy=False``) or return a proxy that loads
            the data when accessed (``lazy=True``).

        Returns
        -------
        ``WorkflowDataType`` instance
            An instance of the component class calling ``load``.
        """
        product_cls = product_model_class_of_file(file_path)
        return (product_cls or Tidy3dBaseModel).from_file(
            file_path,
            lazy=lazy and product_cls is None,
            on_load=cls._check_convergence_and_warnings,
        )

    @staticmethod
    def _check_convergence_and_warnings(stub_data: WorkflowDataType) -> None:
        """Check convergence, divergence, and warnings in the solver log and emit log messages."""
        check_log_msg = (
            "For more information, check 'SimulationData.log' or use 'web.download_log(task_id)'."
        )
        warned_about_warnings = False

        if isinstance(stub_data, SimulationData):
            final_decay_value = stub_data.final_decay_value
            shutoff_value = stub_data.simulation.shutoff
            if stub_data.diverged:
                log.warning("The simulation has diverged! " + check_log_msg)
                warned_about_warnings = True
            elif (shutoff_value != 0) and (final_decay_value > shutoff_value):
                log.warning(
                    f"Simulation final field decay value of {final_decay_value} is greater than "
                    f"the simulation shutoff threshold of {shutoff_value}. Consider running the "
                    "simulation again with a larger 'run_time' duration for more accurate results."
                )

        if (
            not isinstance(
                stub_data,
                (
                    ModeSolverData,
                    MicrowaveModeSolverData,
                    ModeSimulationData,
                    ModalComponentModelerData,
                ),
            )
            and stub_data.log is not None
            and "WARNING" in stub_data.log
            and not warned_about_warnings
        ):
            log.warning("Warning messages were found in the solver log. " + check_log_msg)
