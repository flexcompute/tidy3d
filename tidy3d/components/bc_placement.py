"""Defines placements for boundary conditions."""

from __future__ import annotations

from abc import ABC

from pydantic import Field

from tidy3d.components.types.base import discriminated_union

from .base import Tidy3dBaseModel
from .types import BoxSurface


class AbstractBCPlacement(ABC, Tidy3dBaseModel):
    """Abstract placement for boundary conditions."""


class StructureBoundary(AbstractBCPlacement):
    """Placement of boundary conditions on the boundary of a structure.

    Notes
    -----
    In a charge simulation, a contact placed on a :class:`.ChargeConductorMedium` structure
    covers every face where the metal meets a semiconductor or an insulator.

    Example
    -------
    >>> bc_placement = StructureBoundary(structure="box")
    """

    structure: str = Field(
        title="Structure Name",
        description="Name of the structure.",
    )


class StructureStructureInterface(AbstractBCPlacement):
    """Placement of boundary conditions on the interface between two structures.

    Notes
    -----
    The order of the two names does not matter.

    Example
    -------
    >>> bc_placement = StructureStructureInterface(structures=["box", "sphere"])
    """

    structures: tuple[str, str] = Field(
        title="Structures",
        description="Names of two structures.",
    )


class MediumMediumInterface(AbstractBCPlacement):
    """Placement of boundary conditions on every interface between two mediums.

    Notes
    -----
    The order of the two names does not matter. The background ``medium`` of the simulation
    may be one of them.

    Example
    -------
    >>> bc_placement = MediumMediumInterface(mediums=["dielectric", "metal"])
    """

    mediums: tuple[str, str] = Field(
        title="Mediums",
        description="Names of two mediums.",
    )


class SimulationBoundary(AbstractBCPlacement):
    """Placement of boundary conditions on the faces of the simulation domain.

    Example
    -------
    >>> bc_placement = SimulationBoundary(surfaces=["x-", "x+"])
    """

    surfaces: tuple[BoxSurface, ...] = Field(
        default=("x-", "x+", "y-", "y+", "z-", "z+"),
        title="Surfaces",
        description="Surfaces of simulation domain where to apply boundary conditions.",
    )


class StructureSimulationBoundary(AbstractBCPlacement):
    """Placement of boundary conditions on the part of the simulation domain faces covered by
    a structure.

    Example
    -------
    >>> bc_placement = StructureSimulationBoundary(structure="box", surfaces=["y-", "y+"])
    """

    structure: str = Field(
        title="Structure Name",
        description="Name of the structure.",
    )

    surfaces: tuple[BoxSurface, ...] = Field(
        default=("x-", "x+", "y-", "y+", "z-", "z+"),
        title="Surfaces",
        description="Surfaces of simulation domain where to apply boundary conditions.",
    )


BCPlacementType = discriminated_union(
    StructureBoundary
    | StructureStructureInterface
    | MediumMediumInterface
    | SimulationBoundary
    | StructureSimulationBoundary
)
