"""Utilites for datasets and dataarrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from tidy3d.components.data.plot_safe import static_dataarray_for_plot  # noqa: F401
from tidy3d.components.types.base import discriminated_union
from tidy3d.exceptions import DataError
from tidy3d.log import log

from .data_array import IndexedDataArray, SpatialDataArray
from .unstructured.base import UnstructuredGridDataset
from .unstructured.tetrahedral import TetrahedralGridDataset
from .unstructured.triangular import TriangularGridDataset

if TYPE_CHECKING:
    from tidy3d.components.types import ArrayLike, Bound, InterpMethod

    from .data_array import DataArray

UnstructuredGridDatasetType = TriangularGridDataset | TetrahedralGridDataset

CustomSpatialDataType = SpatialDataArray | UnstructuredGridDatasetType
CustomSpatialDataTypeAnnotated = discriminated_union(UnstructuredGridDatasetType) | SpatialDataArray

ElectricFieldComponentsType = tuple[
    CustomSpatialDataType | None, CustomSpatialDataType | None, CustomSpatialDataType | None
]
ElectricFieldType = ElectricFieldComponentsType | UnstructuredGridDatasetType


def _warn_if_not_covered(data: CustomSpatialDataType, bounds: Bound, label: str) -> None:
    """Warn if spatial ``data`` does not fully cover ``bounds``."""
    if not data.does_cover(bounds=bounds):
        log.warning(f"{label} spatial data array does not fully cover the requested region.")


def _sel_data_inside(
    data: CustomSpatialDataType | None, bounds: Bound, label: str
) -> CustomSpatialDataType | None:
    """Reduce optional spatial ``data`` to ``bounds``, warning if it does not fully cover them."""
    if data is None:
        return None
    _warn_if_not_covered(data, bounds, label)
    return data.sel_inside(bounds=bounds)


def _get_broadcast_selection(
    vals_self: np.ndarray, vals_other: np.ndarray
) -> tuple[np.ndarray | slice, np.ndarray | slice, np.ndarray]:
    """Get selection indices with broadcasting (size-1 broadcasts, else intersection).

    Broadcasting rules (matching develop's xarray behavior):
    - If other has size 1: squeeze it out, use self's coords (broadcast)
    - Otherwise: use intersection

    Returns (sel_self, sel_other, final_vals) where sel can be slice(None) for fast path.
    """
    size_self = len(vals_self)
    size_other = len(vals_other)

    if size_other == 1:
        # Broadcast: other squeezed out, use self's coords
        # Use slices when possible to avoid NumPy advanced indexing dimension collapse
        # when multiple array indices are used together
        if size_self == 1:
            return slice(None), slice(None), vals_self
        return slice(None), np.zeros(size_self, dtype=int), vals_self
    return _get_intersection_selection(vals_self, vals_other)


def _get_intersection_selection(
    vals_self: np.ndarray, vals_other: np.ndarray
) -> tuple[np.ndarray | slice, np.ndarray | slice, np.ndarray]:
    """Get selection indices for intersection only (no broadcasting).

    Returns (sel_self, sel_other, common_vals) where sel can be slice(None) for fast path.
    """
    if np.array_equal(vals_self, vals_other):
        # Fast path: exact match, use slices (creates views, not copies)
        return slice(None), slice(None), vals_self
    common, idx_self, idx_other = np.intersect1d(vals_self, vals_other, return_indices=True)
    # Preserve order from self
    order = np.argsort(idx_self)
    return idx_self[order], idx_other[order], common[order]


def _get_numpy_array(data_array: ArrayLike | DataArray | UnstructuredGridDataset) -> ArrayLike:
    """Get numpy representation of dataarray/dataset values."""
    if isinstance(data_array, UnstructuredGridDataset):
        return data_array.values.values
    if isinstance(data_array, xr.DataArray):
        return data_array.values
    return np.array(data_array)


def _zeros_like(
    data_array: ArrayLike | xr.DataArray | UnstructuredGridDataset,
) -> ArrayLike | xr.DataArray | UnstructuredGridDataset:
    """Get a zeroed replica of dataarray/dataset."""
    if isinstance(data_array, UnstructuredGridDataset):
        return data_array.updated_copy(values=xr.zeros_like(data_array.values))
    if isinstance(data_array, xr.DataArray):
        return xr.zeros_like(data_array)
    return np.zeros_like(data_array)


def _ones_like(
    data_array: ArrayLike | xr.DataArray | UnstructuredGridDataset,
) -> ArrayLike | xr.DataArray | UnstructuredGridDataset:
    """Get a unity replica of dataarray/dataset."""
    if isinstance(data_array, UnstructuredGridDataset):
        return data_array.updated_copy(values=xr.ones_like(data_array.values))
    if isinstance(data_array, xr.DataArray):
        return xr.ones_like(data_array)
    return np.ones_like(data_array)


def _check_same_coordinates(
    a: ArrayLike | xr.DataArray | UnstructuredGridDataset,
    b: ArrayLike | xr.DataArray | UnstructuredGridDataset,
) -> bool:
    """Check whether two array are defined at the same coordinates."""

    # we can have xarray.DataArray's of different types but still same coordinates
    # we will deal with that case separately
    both_xarrays = isinstance(a, xr.DataArray) and isinstance(b, xr.DataArray)
    if (not both_xarrays) and type(a) is not type(b):
        return False

    if isinstance(a, UnstructuredGridDataset):
        if not np.allclose(a.points, b.points) or not np.all(a.cells == b.cells):
            return False

        if isinstance(a, TriangularGridDataset):
            if a.normal_axis != b.normal_axis or a.normal_pos != b.normal_pos:
                return False

    elif isinstance(a, xr.DataArray):
        if a.coords.keys() != b.coords.keys() or a.coords != b.coords:
            return False

    else:
        if np.shape(a) != np.shape(b):
            return False

    return True


def _stored_size(field: CustomSpatialDataType) -> int:
    """Number of stored numbers, counting an unstructured dataset's points and cell table."""
    size = np.asarray(field.values).size
    for grid_attr in ("points", "cells"):
        grid = getattr(field, grid_attr, None)
        if grid is not None:
            size += np.asarray(grid).size
    return size


def _downsample_custom_spatial_data(
    name: str, field: CustomSpatialDataType, dl: float | ArrayLike, method: InterpMethod
) -> CustomSpatialDataType:
    """Return ``field`` resampled onto a uniform Cartesian grid of spacing ``dl``.

    Shared by the ``perturbed_mediums_copy`` implementations on ``Scene`` and ``Simulation``,
    which otherwise embed the field at its native resolution -- large enough, for a
    device-scale charge solve, to dominate the uploaded simulation file. ``method`` is the
    caller's ``interp_method``, so a field resampled here is not smoothed by an interpolation
    the caller did not ask for.
    """
    coarse = field.downsample(dl=dl, method=method)

    before = _stored_size(field)
    after = _stored_size(coarse)
    if after < before:
        log.info(
            f"Down-sampled '{name}' from {before} to {after} values using 'downsample_dl={dl}'."
        )
    elif after > before:
        # Naming the field keys the once-per-message suppression to it, so a bias sweep
        # reports each field once rather than once per voltage.
        log.warning(
            f"Down-sampling '{name}' with 'downsample_dl={dl}' grew it from {before} to "
            f"{after} values. Use a coarser 'downsample_dl' to reduce the simulation size.",
            log_once=True,
        )

    return coarse


def _as_custom_spatial_data(name: str, field: Any) -> CustomSpatialDataType:
    """Return ``field`` as a type that supports spatial restriction.

    Consumers such as ``perturbed_mediums_copy`` call ``sel_inside``/``does_cover`` on
    these fields, which a plain ``xarray.DataArray`` does not provide. A purely spatial
    one is promoted; anything else raises here rather than surfacing as an
    ``AttributeError`` from deep inside the caller.
    """
    if isinstance(field, (SpatialDataArray, UnstructuredGridDataset)):
        return field

    hint = ""
    if isinstance(field, xr.DataArray):
        if set(field.dims) == {"x", "y", "z"}:
            # spatial already, just untyped -- promote it, since the background-medium
            # path in 'Scene.perturbed_mediums_copy' has always accepted this shape
            return SpatialDataArray(field.transpose("x", "y", "z"))

        extra = [dim for dim in field.dims if dim not in ("x", "y", "z")]
        if extra:
            selectors = ", ".join(f"{dim}=0" for dim in extra)
            hint = (
                f" It carries {extra} beyond the spatial dimensions. Drop them on the "
                "unstructured dataset before interpolating -- "
                f"'dataset.isel({selectors}, drop=True).interp(x=..., y=..., z=...)' "
                "returns a 'SpatialDataArray'. Dropping them on this result instead "
                "leaves it a plain 'DataArray'."
            )
        else:
            hint = f" It spans {list(field.dims)}, not all of 'x', 'y', and 'z'."

    raise DataError(
        f"'{name}' must be a 'SpatialDataArray', 'TriangularGridDataset', or "
        f"'TetrahedralGridDataset', got '{type(field).__name__}'.{hint}"
    )


def _flat_values(values: xr.DataArray) -> IndexedDataArray:
    """Unstructured values without their length-1 non-spatial dimensions."""
    return IndexedDataArray(
        np.asarray(values.data).reshape(-1), coords={"index": values.index.data}
    )


def _as_electric_field_component(name: str, component: Any) -> CustomSpatialDataType:
    """Return one component of an electric field with a single value per point.

    A component selected from a vector dataset, e.g. ``E.sel(voltage=1, axis=0)``, keeps
    ``axis`` and ``voltage`` at length 1. They are dropped, since components keeping different
    ``axis`` labels do not align when combined. A structured component is put in ``x, y, z``
    order, since the components are combined by array position.
    """
    component = _as_custom_spatial_data(name, component)
    if isinstance(component, SpatialDataArray):
        return component.transpose("x", "y", "z")
    if not component._non_spatial_dims:
        return component
    values = component.values
    extra = [dim for dim in component._non_spatial_dims if values.sizes[dim] > 1]
    if extra:
        raise DataError(
            f"'{name}' carries {extra} beyond the spatial dimensions. Select a single value "
            "before applying it, e.g. 'E.sel(voltage=1, axis=0)'."
        )
    return component.updated_copy(values=_flat_values(values), deep=False)


def _as_electric_field_components(field: ElectricFieldType) -> ElectricFieldComponentsType:
    """Return an electric field as its components along x, y, and z.

    ``field`` is either a tuple ``(Ex, Ey, Ez)`` of scalar spatial fields, with ``None`` for a
    zero component, or an unstructured dataset whose values carry an ``axis`` dimension labelled
    0, 1, 2, as ``SteadyElectricFieldData.E`` does after selecting one voltage.
    """
    if isinstance(field, UnstructuredGridDataset) and "axis" in field._non_spatial_dims:
        values = field.values
        extra = [dim for dim in field._non_spatial_dims if dim != "axis" and values.sizes[dim] > 1]
        if extra:
            raise DataError(
                f"'electric_field' carries {extra} beyond 'axis'. Select a single value "
                "before applying it, e.g. 'E.sel(voltage=1)'."
            )
        labels = values.axis.values.tolist()
        if sorted(labels) != [0, 1, 2]:
            raise DataError(
                f"'electric_field' must have the components 0, 1, 2 along 'axis', got {labels}."
            )
        return tuple(
            field.updated_copy(values=_flat_values(values.sel(axis=axis)), deep=False)
            for axis in range(3)
        )

    if isinstance(field, tuple) and len(field) == 3:
        if all(component is None for component in field):
            raise DataError("At least one component of 'electric_field' must be provided.")
        return tuple(
            None
            if component is None
            else _as_electric_field_component(f"electric_field[{axis}]", component)
            for axis, component in enumerate(field)
        )

    raise DataError(
        "'electric_field' must be a tuple '(Ex, Ey, Ez)' of spatial fields or an unstructured "
        f"dataset with an 'axis' dimension of length 3, got '{type(field).__name__}'."
    )


def _prepare_electric_field(
    field: ElectricFieldType | None, downsample_dl: float | ArrayLike | None, method: InterpMethod
) -> ElectricFieldComponentsType | None:
    """Return an electric field as its components, downsampled when ``downsample_dl`` is given."""
    if field is None:
        return None
    components = _as_electric_field_components(field)
    if downsample_dl is None:
        return components
    return tuple(
        None
        if component is None
        else _downsample_custom_spatial_data(
            name=f"electric_field[{axis}]", field=component, dl=downsample_dl, method=method
        )
        for axis, component in enumerate(components)
    )


def _restrict_electric_field(
    components: ElectricFieldComponentsType, bounds: Bound, where: str
) -> ElectricFieldComponentsType:
    """Components restricted to ``bounds``, warning when they do not cover ``where``."""
    if not all(component is None or component.does_cover(bounds) for component in components):
        log.warning(f"Provided 'electric_field' does not fully cover {where}.")
    return tuple(
        None if component is None else component.sel_inside(bounds) for component in components
    )
