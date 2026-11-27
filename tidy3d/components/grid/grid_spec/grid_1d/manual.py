"""Manual one-dimensional grid specifications."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flexcompute.core.validation import raise_first_error
from flexcompute.em.grid.validation import (
    validate_boundary_coords,
    validate_uniform_grid_spacing,
)
from pydantic import (
    Field,
    PositiveFloat,
    field_validator,
)

from tidy3d.components.grid.grid import Coords1D
from tidy3d.constants import MICROMETER
from tidy3d.exceptions import SetupError

if TYPE_CHECKING:
    pass


from .base import GridSpec1d


class UniformGrid(GridSpec1d):
    """Uniform 1D grid. The most standard way to define a simulation is to use a constant grid size in each of the three directions.

    Example
    -------
    >>> grid_1d = UniformGrid(dl=0.1)

    See Also
    --------

    :class:`.QuasiUniformGrid`
        Specification for quasi-uniform grid along a given dimension.

    :class:`.AutoGrid`
        Specification for non-uniform grid along a given dimension.

    **Notebooks:**
        * `Photonic crystal waveguide polarization filter <../../notebooks/PhotonicCrystalWaveguidePolarizationFilter.html>`_
        * `Using automatic nonuniform meshing <../../notebooks/AutoGrid.html>`_
    """

    dl: PositiveFloat = Field(
        title="Grid Size",
        description="Grid size for uniform grid generation.",
        json_schema_extra={"units": MICROMETER},
    )

    @field_validator("dl")
    @classmethod
    def _validate_dl(cls, val: PositiveFloat) -> PositiveFloat:
        """
        Ensure 'dl' is not too small.
        """
        # Stays a field check: the 1D grids keep their schema in the mirror, so there is no
        # moved schema for the construction path to run this rule on.
        raise_first_error(validate_uniform_grid_spacing(val), SetupError)
        return val


class CustomGridBoundaries(GridSpec1d):
    """Custom 1D grid supplied as a list of grid cell boundary coordinates.

    Example
    -------
    >>> grid_1d = CustomGridBoundaries(coords=[-0.2, 0.0, 0.2, 0.4, 0.5, 0.6, 0.7])
    """

    coords: Coords1D = Field(
        title="Grid Boundary Coordinates",
        description="An array of grid boundary coordinates.",
        json_schema_extra={"units": MICROMETER},
    )

    @field_validator("coords")
    @classmethod
    def _validate_coords(cls, val: Coords1D) -> Coords1D:
        """
        Ensure 'coords' is sorted and has at least 2 entries.
        """
        # Stays a field check: the 1D grids keep their schema in the mirror, so there is no
        # moved schema for the construction path to run this rule on.
        raise_first_error(validate_boundary_coords(val), SetupError)
        return val


class CustomGrid(GridSpec1d):
    """Custom 1D grid supplied as a list of grid cell sizes centered on the simulation center.

    Example
    -------
    >>> grid_1d = CustomGrid(dl=[0.2, 0.2, 0.1, 0.1, 0.1, 0.2, 0.2])
    """

    dl: tuple[PositiveFloat, ...] = Field(
        title="Customized grid sizes.",
        description="An array of custom nonuniform grid sizes. The resulting grid is centered on "
        "the simulation center such that it spans the region "
        "``(center - sum(dl)/2, center + sum(dl)/2)``, unless a ``custom_offset`` is given. "
        "Note: if supplied sizes do not cover the simulation size, the first and last sizes "
        "are repeated to cover the simulation domain.",
        json_schema_extra={"units": MICROMETER},
    )

    custom_offset: float | None = Field(
        default=None,
        title="Customized grid offset.",
        description="The starting coordinate of the grid which defines the simulation center. "
        "If ``None``, the simulation center is set such that it spans the region "
        "``(center - sum(dl)/2, center + sum(dl)/2)``.",
        json_schema_extra={"units": MICROMETER},
    )
