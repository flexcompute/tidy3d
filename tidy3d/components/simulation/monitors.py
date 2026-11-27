"""Monitor storage estimates and geometry/frequency validation for Yee simulations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import autograd.numpy as np
from flexcompute.em.material.medium.comparison import optical_medium_key

from tidy3d.components.base import cached_property
from tidy3d.components.data.point_cloud import (
    POINT_CLOUD_PERMITTIVITY_COMPONENTS,
    point_cloud_nearest_sampled_cells_upper_bound,
    point_cloud_num_sampled_grid_fields,
    point_cloud_sampled_cells_upper_bound,
)
from tidy3d.components.diffraction import (
    diffraction_monitor_storage_size,
)
from tidy3d.components.geometry.base import Box
from tidy3d.components.monitor import (
    DiffractionMonitor,
    DipoleEmissionMonitor,
    PointCloudFieldMonitor,
    PointCloudPermittivityMonitor,
    SurfaceIntegrationMonitor,
)
from tidy3d.components.scene import Scene
from tidy3d.components.structure import _require_public_optical_medium
from tidy3d.exceptions import SetupError

if TYPE_CHECKING:
    from tidy3d.components.grid.grid import Coords1D
    from tidy3d.components.medium import AbstractMedium, MediumType3D
    from tidy3d.components.monitor import AbstractGaussianOverlapMonitor, FieldMonitor, Monitor
    from tidy3d.components.structure import Structure
    from tidy3d.components.types import Coordinate
    from tidy3d.components.types.monitor import MonitorType


def _monitor_num_cells(self: Any, monitor: Monitor) -> int:
    """Total number of cells included in monitor based on simulation grid."""

    if isinstance(monitor, PointCloudFieldMonitor):
        return point_cloud_sampled_cells_upper_bound(
            num_cells=self.grid.num_cells,
            symmetry=self.symmetry,
            num_points=monitor.num_points,
            num_fields=point_cloud_num_sampled_grid_fields(monitor.fields),
        )
    if isinstance(monitor, PointCloudPermittivityMonitor):
        return point_cloud_nearest_sampled_cells_upper_bound(
            num_cells=self.grid.num_cells,
            symmetry=self.symmetry,
            num_points=monitor.num_points,
            num_components=len(POINT_CLOUD_PERMITTIVITY_COMPONENTS),
        )

    def num_cells_in_monitor(monitor: Monitor) -> int:
        """Get the number of measurement cells in a monitor given the simulation grid and
        downsampling."""
        if not self.intersects(monitor.geometry):
            # Monitor is outside of simulation domain; can happen e.g. for integration surfaces
            return 0
        num_cells = self.discretize_monitor(monitor).num_cells
        # take monitor downsampling into account
        num_cells = monitor.downsampled_num_cells(num_cells)
        return np.prod(np.array(num_cells, dtype=np.int64))

    if isinstance(monitor, SurfaceIntegrationMonitor):
        return sum(num_cells_in_monitor(mnt) for mnt in monitor.integration_surfaces)
    return num_cells_in_monitor(monitor)


@classmethod
def _projection_monitor_mediums_in_bounds(
    cls: Any,
    center: Coordinate,
    size: Coordinate,
    monitor: FieldMonitor
    | SurfaceIntegrationMonitor
    | DiffractionMonitor
    | AbstractGaussianOverlapMonitor,
    structures: list[Structure],
) -> set[MediumType3D]:
    """Get media intersecting the in-domain portion of a projection surface or monitor."""

    sim_box = Box(center=center, size=size).to_static()
    monitor = monitor.to_static()
    structures = [structure.to_static() for structure in structures]
    mediums = set()
    has_nonzero_measure_region = False
    has_zero_measure_clip = False
    surfaces = [monitor]
    if isinstance(monitor, SurfaceIntegrationMonitor):
        surfaces = monitor.integration_surfaces

    for surface in surfaces:
        intersection_bounds = Box.bounds_intersection(surface.bounds, sim_box.bounds)
        if not all(bmin <= bmax for bmin, bmax in zip(*intersection_bounds)):
            continue

        clipped_surface = Box.from_bounds(*intersection_bounds).to_static()
        num_zero_dims = clipped_surface.size.count(0.0)
        if num_zero_dims == 1:
            has_nonzero_measure_region = True
            mediums.update(
                cls._projection_monitor_media_on_plane(
                    test_object=clipped_surface,
                    plane=clipped_surface,
                    structures=structures,
                )
            )
        elif num_zero_dims == 2 and sim_box.size.count(0.0) == 1:
            has_nonzero_measure_region = True
            mediums.update(
                cls._projection_monitor_media_on_plane(
                    test_object=clipped_surface,
                    plane=sim_box,
                    structures=structures,
                )
            )
        else:
            has_zero_measure_clip = True

    if has_zero_measure_clip and not has_nonzero_measure_region:
        raise SetupError(
            f"All in-domain clipped portions of '{monitor.name}' ({monitor.type}) collapse "
            "to zero-measure sets after clipping to the simulation bounds. "
            "Projection surfaces must have a nonzero in-domain integration region "
            "(area in 3D or line length in 2D)."
        )

    return mediums


@classmethod
def _projection_monitor_media_on_plane(
    cls: Any,
    test_object: Box,
    plane: Box,
    structures: list[Structure],
) -> set[MediumType3D]:
    """Get media intersecting a planar or line-like test object within a given plane."""

    test_shapes = plane.intersections_with(test_object)
    medium_shapes = Scene._filter_structures_plane_medium(structures, plane)
    mediums = set()

    for test_shape in test_shapes:
        if test_shape.is_empty:
            continue

        for medium, medium_shape in medium_shapes:
            overlap = test_shape & medium_shape
            if overlap.area > 0 or overlap.length > 0:
                mediums.add(medium)

    return mediums


def _monitors_data_size(self: Any, tmesh: Coords1D) -> dict[str, float]:
    """Map monitor names to estimated storage sizes for a resolved time mesh."""
    data_size = {}
    for monitor in self.monitors:
        if isinstance(monitor, DiffractionMonitor):
            medium = self.monitor_medium(monitor)
            storage_size = float(diffraction_monitor_storage_size(self, monitor, medium))
        else:
            num_cells = self._monitor_num_cells(monitor)
            storage_size = float(monitor.storage_size(num_cells=num_cells, tmesh=tmesh))
        if isinstance(monitor, DipoleEmissionMonitor) and self.precision == "double":
            storage_size *= 2
        elif (
            isinstance(monitor, (PointCloudFieldMonitor, PointCloudPermittivityMonitor))
            and not isinstance(monitor, DipoleEmissionMonitor)
            and self.precision == "double"
        ):
            points_size = np.asarray(monitor.points.values).nbytes
            storage_size = points_size + 2 * (storage_size - points_size)
        data_size[monitor.name] = storage_size
    return data_size


@cached_property
def monitors_data_size(self: Any) -> dict[str, float]:
    """Dictionary mapping monitor names to their estimated storage size in bytes."""
    return self._monitors_data_size(self.tmesh)


def _monitor_media(self: Any, monitor: MonitorType) -> set[MediumType3D]:
    """Media of the structures the given monitor intersects, as stored on them: protected
    references stay unresolved. Empty when the monitor lies in the background medium."""
    # a box monitor is tested itself so that its ``exclude_surfaces`` still apply
    test_object = monitor if isinstance(monitor, Box) else monitor.geometry
    sim_box = Box(center=self.center, size=self.size)
    if test_object.size.count(0.0) == 2 and sim_box.size.count(0.0) == 1:
        # a line monitor in a 2D simulation is a surface within the simulation plane
        return self._projection_monitor_media_on_plane(
            test_object=test_object.to_static(),
            plane=sim_box,
            structures=[structure.to_static() for structure in self.structures],
        )
    return Scene.intersecting_media(test_object, self.structures)


def monitor_medium(self: Any, monitor: MonitorType) -> AbstractMedium:
    """Return the medium in which the given monitor resides.

    Parameters
    -------
    monitor : :class:`.Monitor`
        Monitor whose associated medium is to be returned.

    Returns
    -------
    :class:`.AbstractMedium`
        Medium associated with the given :class:`.Monitor`.
    """
    medium_set = {_require_public_optical_medium(medium) for medium in self._monitor_media(monitor)}
    if len({optical_medium_key(medium) for medium in medium_set}) > 1:
        raise SetupError(  # post-init-tidy3d-error: ignore
            f"Monitor '{monitor.name}' intersects more than one medium."
        )
    medium = medium_set.pop() if medium_set else self.medium
    return _require_public_optical_medium(medium)
