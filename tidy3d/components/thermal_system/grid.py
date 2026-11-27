"""Defines the Cartesian grid of a Thermal System simulation."""

from __future__ import annotations

from pydantic import Field, NonNegativeFloat, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.geometry.utils import GeometryType
from tidy3d.components.grid.grid_spec.grid_1d.manual import CustomGridBoundaries, UniformGrid
from tidy3d.components.types import TYPE_TAG_STR, CoordinateOptional
from tidy3d.components.types.base import discriminated_union
from tidy3d.constants import MICROMETER


class ThermalSystemAutoGrid(Tidy3dBaseModel):
    """Specification for automatic non-uniform grid along a given dimension of a
    :class:`ThermalSystemSimulation`.

    Notes
    -----

        **Practical Advice**

        Verify convergence by comparing results at two resolutions, for example at two values of
        ``min_steps_per_geometry``. Refine a region that needs finer cells with a
        :class:`ThermalSystemMeshOverride` with ``shadow=False``, which keeps the faces of the
        structures it covers on the grid.

    Example
    -------
    >>> grid_1d = ThermalSystemAutoGrid(min_steps_per_geometry=8, max_scale=1.4)

    See Also
    --------

    :class:`.UniformGrid`
        Uniform 1D grid.

    :class:`ThermalSystemGridSpec`
        Collective grid specification for all three dimensions.
    """

    min_steps_per_sim_size: PositiveFloat = Field(
        default=10,
        title="Minimal Number of Steps Per Simulation Domain Size",
        description="Minimal number of steps per longest edge length of simulation domain "
        "bounding box.",
    )

    min_steps_per_geometry: PositiveFloat | None = Field(
        default=4,
        title="Minimum Steps Per Geometry Size",
        description="Minimal number of steps per bounding-box size of each structure along this "
        "dimension. ``None`` sets no minimum and only places the structure faces as grid "
        "boundaries; a structure thinner than about half the finest grid size requested along "
        "this dimension, or than ``dl_min`` when set, can then get no cells. Give thin structures "
        "a step count or a :class:`ThermalSystemMeshOverride`.",
    )

    max_scale: float = Field(
        default=1.4,
        title="Maximum Grid Size Scaling",
        description="Sets the maximum ratio between any two consecutive grid steps.",
    )

    dl_min: NonNegativeFloat | None = Field(
        default=None,
        title="Lower Bound of Grid Size",
        description="Lower bound of the grid size along this dimension regardless of structures "
        "present in the simulation, including mesh override structures. It is a soft bound, "
        "meaning that the actual minimal grid size might be slightly smaller. If ``None`` or 0, "
        "no lower bound is applied.",
        json_schema_extra={"units": MICROMETER},
    )


class ThermalSystemMeshOverride(Tidy3dBaseModel):
    """Defines an object that is only used in the process of generating the grid of a
    :class:`ThermalSystemSimulation`.

    Notes
    -----

        The grid size can be specified directly through ``dl`` (an absolute grid size), or
        relative to the region through ``min_steps_per_geometry`` (the minimum number of grid
        steps spanning its bounding box along each dimension). When both are set along a
        dimension, the final grid size is the minimum (finer) of the two.

    Example
    -------
    >>> from tidy3d import Box
    >>> override = ThermalSystemMeshOverride(geometry=Box(size=(2, 2, 0.2)), dl=(0.05, 0.05, None))
    """

    geometry: GeometryType = Field(
        title="Geometry",
        description="Defines geometric properties of the region.",
        discriminator=TYPE_TAG_STR,
    )

    dl: tuple[PositiveFloat | None, PositiveFloat | None, PositiveFloat | None] = Field(
        default=(None, None, None),
        title="Grid Size",
        description="Grid size along x, y, z directions. Use ``None`` along a dimension to apply "
        "no override there. A grid size needs a :class:`ThermalSystemAutoGrid` along its "
        "dimension, and is ignored along a dimension where the simulation has zero size.",
        json_schema_extra={"units": MICROMETER},
    )

    min_steps_per_geometry: tuple[
        PositiveFloat | None, PositiveFloat | None, PositiveFloat | None
    ] = Field(
        default=(None, None, None),
        title="Minimum Steps Per Bounding Box Size",
        description="Minimum number of grid steps spanning the bounding box of ``geometry`` along "
        "x, y, z directions; it is ignored along dimensions where the bounding box size is zero "
        "or infinite. Use ``None`` along a dimension to apply no override there.",
    )

    shadow: bool = Field(
        default=True,
        title="Grid Size Choice In Structure Overlapping Region",
        description="In the intersection region, grid size is decided by the latter added region "
        "when ``shadow=True``; or the region of smaller grid size when ``shadow=False``. Mesh "
        "override regions are added after the structures. A ``shadow=False`` region lowers the "
        "grid size in the regions it overlaps and keeps the faces of the structures it covers on "
        "the grid, reusing a nearby existing grid line at its bounding box where possible instead "
        "of always adding a new one.",
    )


ThermalSystemGridAxisType = discriminated_union(
    UniformGrid | CustomGridBoundaries | ThermalSystemAutoGrid
)


class ThermalSystemGridSpec(Tidy3dBaseModel):
    """Collective grid specification for all three dimensions of a
    :class:`ThermalSystemSimulation`, shared by the whole domain.

    Example
    -------
    >>> from tidy3d import CustomGridBoundaries, UniformGrid
    >>> grid_spec = ThermalSystemGridSpec.auto(min_steps_per_geometry=8)
    >>> grid_spec = ThermalSystemGridSpec.uniform(dl=0.1)
    >>> grid_spec = ThermalSystemGridSpec(
    ...     grid_x=UniformGrid(dl=0.1),
    ...     grid_y=UniformGrid(dl=0.1),
    ...     grid_z=CustomGridBoundaries(coords=[0, 0.5, 1.0, 2.0]),
    ... )
    """

    grid_x: ThermalSystemGridAxisType | None = Field(
        default_factory=ThermalSystemAutoGrid,
        title="Grid specification along x-axis",
        description="Grid specification along x-axis. Ignored when the simulation has zero size "
        "along x, which is meshed with one cell; only then may it be ``None``.",
    )

    grid_y: ThermalSystemGridAxisType | None = Field(
        default_factory=ThermalSystemAutoGrid,
        title="Grid specification along y-axis",
        description="Grid specification along y-axis. Ignored when the simulation has zero size "
        "along y, which is meshed with one cell; only then may it be ``None``.",
    )

    grid_z: ThermalSystemGridAxisType | None = Field(
        default_factory=ThermalSystemAutoGrid,
        title="Grid specification along z-axis",
        description="Grid specification along z-axis. Ignored when the simulation has zero size "
        "along z, which is meshed with one cell; only then may it be ``None``.",
    )

    override_structures: tuple[ThermalSystemMeshOverride, ...] = Field(
        default=(),
        title="Grid specification override structures",
        description="A set of regions that set the grid size of the automatic grids. Note: it "
        "only takes effect along dimensions that use a :class:`ThermalSystemAutoGrid`.",
    )

    snapping_points: tuple[CoordinateOptional, ...] = Field(
        default=(),
        title="Grid specification snapping_points",
        description="A set of points that enforce grid boundaries to pass through them. Each "
        "coordinate other than ``None`` "
        "places a boundary at that position along its axis, for example ``(None, None, 0.5)`` "
        "the plane z=0.5. Along an axis with a :class:`ThermalSystemAutoGrid`, some points might "
        "be skipped if they are too close to other grid boundaries or to the domain bounds, and a "
        "point close to a single structure or override face takes its place. A coordinate along an axis with a "
        ":class:`.UniformGrid` or :class:`.CustomGridBoundaries` must already be one of its "
        "boundaries. A coordinate along an axis where the simulation has zero size is ignored.",
        json_schema_extra={"units": MICROMETER},
    )

    @classmethod
    def auto(
        cls,
        min_steps_per_sim_size: PositiveFloat = 10,
        min_steps_per_geometry: PositiveFloat | None = 4,
        max_scale: float = 1.4,
        override_structures: tuple[ThermalSystemMeshOverride, ...] = (),
        snapping_points: tuple[CoordinateOptional, ...] = (),
        dl_min: NonNegativeFloat | None = None,
    ) -> ThermalSystemGridSpec:
        """Use the same :class:`ThermalSystemAutoGrid` along each of the three directions.

        Parameters
        ----------
        min_steps_per_sim_size : PositiveFloat = 10
            Minimal number of steps per longest edge length of simulation domain bounding box.
        min_steps_per_geometry : PositiveFloat | None = 4
            Minimal number of steps per bounding-box size of each structure along each dimension.
        max_scale : float = 1.4
            Sets the maximum ratio between any two consecutive grid steps.
        override_structures : tuple[:class:`ThermalSystemMeshOverride`, ...] = ()
            Regions that set the grid size of the automatic grids.
        snapping_points : tuple[CoordinateOptional, ...] = ()
            Points the grid boundaries pass through, unless too close to other boundaries.
        dl_min : NonNegativeFloat | None = None
            Lower bound of grid size.

        Returns
        -------
        :class:`ThermalSystemGridSpec`
            :class:`ThermalSystemGridSpec` with the same automatic grid settings in each direction.
        """
        grid_1d = ThermalSystemAutoGrid(
            min_steps_per_sim_size=min_steps_per_sim_size,
            min_steps_per_geometry=min_steps_per_geometry,
            max_scale=max_scale,
            dl_min=dl_min,
        )
        return cls(
            grid_x=grid_1d,
            grid_y=grid_1d,
            grid_z=grid_1d,
            override_structures=override_structures,
            snapping_points=snapping_points,
        )

    @classmethod
    def uniform(cls, dl: PositiveFloat) -> ThermalSystemGridSpec:
        """Use the same :class:`.UniformGrid` along each of the three directions.

        Parameters
        ----------
        dl : PositiveFloat
            Grid size for uniform grid generation.

        Returns
        -------
        :class:`ThermalSystemGridSpec`
            :class:`ThermalSystemGridSpec` with the same uniform grid size in each direction.
        """
        grid_1d = UniformGrid(dl=dl)
        return cls(grid_x=grid_1d, grid_y=grid_1d, grid_z=grid_1d)
