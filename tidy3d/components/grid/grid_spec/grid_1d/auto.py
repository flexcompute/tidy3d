"""Automatic one-dimensional grid specifications."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import (
    Field,
    NonNegativeFloat,
    PositiveFloat,
)

from tidy3d.components.grid.mesher import GradedMesher, MesherType
from tidy3d.constants import MICROMETER

if TYPE_CHECKING:
    pass


from .base import GridSpec1d
from .manual import CustomGrid, CustomGridBoundaries, UniformGrid


class AbstractAutoGrid(GridSpec1d):
    """Specification for non-uniform or quasi-uniform grid along a given dimension."""

    max_scale: float = Field(
        default=1.4,
        title="Maximum Grid Size Scaling",
        description="Sets the maximum ratio between any two consecutive grid steps.",
        ge=1.2,
        lt=2.0,
    )

    mesher: MesherType = Field(
        default_factory=GradedMesher,
        title="Grid Construction Tool",
        description="The type of mesher to use to generate the grid automatically.",
    )

    dl_min: NonNegativeFloat | None = Field(
        default=None,
        title="Lower Bound of Grid Size",
        description="Lower bound of the grid size along this dimension regardless of "
        "structures present in the simulation, including override structures "
        "with ``enforced=True``. It is a soft bound, meaning that the actual minimal "
        "grid size might be slightly smaller. If ``None`` or 0, a heuristic lower bound "
        "value will be applied.",
        json_schema_extra={"units": MICROMETER},
    )


class QuasiUniformGrid(AbstractAutoGrid):
    """Similar to :class:`.UniformGrid` that generates uniform 1D grid, but grid positions
    are locally fine tuned to be snaped to snapping points and the edges of structure bounding boxes.
    Internally, it is using the same meshing method as :class:`.AutoGrid`, but it ignores material information in
    favor for a user-defined grid size.

    Example
    -------
    >>> grid_1d = QuasiUniformGrid(dl=0.1)

    See Also
    --------

    :class:`.UniformGrid`
        Uniform 1D grid.

    :class:`.AutoGrid`
        Specification for non-uniform grid along a given dimension.

    **Notebooks:**
        * `Using automatic nonuniform meshing <../../notebooks/AutoGrid.html>`_
    """

    dl: PositiveFloat = Field(
        title="Grid Size",
        description="Grid size for quasi-uniform grid generation. Grid size at some locations can be "
        "slightly smaller.",
        json_schema_extra={"units": MICROMETER},
    )


class AutoGrid(AbstractAutoGrid):
    """Specification for non-uniform grid along a given dimension.

    Notes
    -----

        **Practical Advice**

        Recommended ``min_steps_per_wvl`` values:

        - **10** (default): Quick estimates and sanity checks only.
        - **15-20**: Good accuracy for most simulations. Verify convergence by comparing results
          at two resolutions.
        - **Higher**: Only if convergence tests show the result hasn't settled. Can be expensive —
          use judiciously.

        Ensure that geometric features (thin slabs, narrow gaps) are covered by at least 2 grid cells.
        For a typical 220 nm SOI waveguide, fewer than 10 cells in z is often sufficient.

    Example
    -------
    >>> grid_1d = AutoGrid(min_steps_per_wvl=16, max_scale=1.4)

    See Also
    --------

    :class:`.UniformGrid`
        Uniform 1D grid.

    :class:`.GridSpec`
        Collective grid specification for all three dimensions.

    **Notebooks:**
        * `Using automatic nonuniform meshing <../../notebooks/AutoGrid.html>`_

    **Lectures:**
        *  `Time step size and CFL condition in FDTD <https://www.flexcompute.com/fdtd101/Lecture-7-Time-step-size-and-CFL-condition-in-FDTD/>`_
        *  `Numerical dispersion in FDTD <https://www.flexcompute.com/fdtd101/Lecture-8-Numerical-dispersion-in-FDTD/>`_
    """

    min_steps_per_wvl: float = Field(
        default=10.0,
        title="Minimal Number of Steps Per Wavelength",
        description="Minimal number of steps per wavelength in each medium.",
        ge=6.0,
    )

    min_steps_per_sim_size: float = Field(
        default=10.0,
        title="Minimal Number of Steps Per Simulation Domain Size",
        description="Minimal number of steps per longest edge length of simulation domain "
        "bounding box. This is useful when the simulation domain size is subwavelength.",
        ge=1.0,
    )


GridType = UniformGrid | CustomGrid | AutoGrid | CustomGridBoundaries | QuasiUniformGrid
