"""Task-file boundary helpers for public Tidy3D, plus schema-file I/O shared with result data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tidy3d.em.translate import from_tidy3d, to_tidy3d

if TYPE_CHECKING:
    from os import PathLike


def from_tidy3d_file(path: str | PathLike[str]) -> object:
    """Load a public Tidy3D task file and convert it to a schema task object."""

    from tidy3d import Tidy3dBaseModel
    from tidy3d.plugins.smatrix.component_modelers import modal as _modal  # noqa: F401

    return from_tidy3d(Tidy3dBaseModel.from_file(path))


def to_tidy3d_file(schema_task: object, path: str | PathLike[str]) -> str | PathLike[str]:
    """Convert a schema task object and write a public Tidy3D task file."""

    to_tidy3d(schema_task).to_file(path)
    return path


def from_em_schema_file(path: str | PathLike[str]) -> object:
    """Load a backend schema task or result-data file."""

    from flexcompute.em.schema.tidy3d.components.base import Tidy3dBaseModel

    # Registers the Thermal System schema types (ThermalSystemSimulation,
    # ThermalSystemSimulationData), which no other schema module imports, so ``from_file`` can
    # resolve them.
    from flexcompute.solver.thermal_system.schema import (
        data as _thermal_system,  # noqa: F401
    )

    return Tidy3dBaseModel.from_file(path)


def to_em_schema_file(schema_object: object, path: str | PathLike[str]) -> str | PathLike[str]:
    """Write a backend schema task or result-data object."""

    schema_object.to_file(path)
    return path
