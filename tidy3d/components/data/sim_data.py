"""Simulation Level Data"""

from __future__ import annotations

import json
import pathlib
import re
import types
from abc import ABC
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, TypeVar, Union, get_args, get_origin

import h5py
import numpy as np
import xarray as xr
from flexcompute.em.numerical.raw import field_data as field_data_numerics
from flexcompute.em.numerical.raw import (
    source_normalization as source_normalization_numerics,
)
from pydantic import Field, ValidationError

from tidy3d.components.autograd.field_source_pca import FieldSourcePCAProcessor
from tidy3d.components.autograd.monitor_names import adjoint_monitor_name
from tidy3d.components.autograd.source_factory import (
    fold_adjoint_current_source_samples_outside_bounds,
)
from tidy3d.components.base import (
    _LAZY_PROXY_UNHANDLED,
    TRACED_FIELD_KEYS_ATTR,
    Tidy3dBaseModel,
    _make_lazy_proxy,
    cached_property,
)
from tidy3d.components.base_sim.data.sim_data import AbstractSimulationData
from tidy3d.components.file_util import json_string_from_hdf5
from tidy3d.components.grid.grid_spec import GridSpec
from tidy3d.components.medium.protected import has_protected_media
from tidy3d.components.simulation import Simulation
from tidy3d.components.source.current import CustomCurrentSource
from tidy3d.components.source.field import (
    CHEB_GRID_WIDTH,
    CRITICAL_FREQUENCY_FACTOR,
    PlaneWave,
)
from tidy3d.components.source.time import GaussianPulse
from tidy3d.components.source.utils import GaussianBeamType, SourceType
from tidy3d.components.types.base import discriminated_union
from tidy3d.components.types.monitor_data import MonitorDataType, MonitorDataTypes
from tidy3d.components.viz import add_ax_if_none, equal_aspect
from tidy3d.exceptions import AdjointError, DataError, SetupError, Tidy3dKeyError
from tidy3d.log import log

from .data_array import FreqDataArray, TimeDataArray, _TracedDataset
from .monitor_data import (
    AbstractFieldData,
    FieldData,
    FieldStructureData,
    FieldStructureTimeData,
    FieldTimeData,
    PointCloudFieldData,
    PointCloudPermittivityData,
    SurfaceFieldStructureData,
)
from .optical_generation import (
    compute_optical_generation,
    compute_per_component_optical_generation,
)
from .structure_loss import (
    compute_per_structure_loss,
    compute_specific_absorption_rate,
    heat_medium_densities,
)
from .utils import static_dataarray_for_plot

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from os import PathLike
    from typing import Literal

    from matplotlib.colors import Colormap
    from numpy.typing import NDArray

    from tidy3d.compat import Self
    from tidy3d.components.material.types import StructureMediumType
    from tidy3d.components.medium import AbstractMedium
    from tidy3d.components.monitor import Monitor
    from tidy3d.components.types import Ax, Axis, ColormapType, FieldVal, PlotScale

    from .data_array import (
        DataArray,
        ScalarFieldDataArray,
        StructureLossDataArray,
        StructureLossTimeDataArray,
    )
    from .optical_generation import OpticalGenerationData


def _flatten_monitor_annotation(annotation: Any) -> tuple[type, ...]:
    """Flatten monitor-field annotations into concrete monitor classes."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        return tuple(
            child for arg in get_args(annotation) for child in _flatten_monitor_annotation(arg)
        )
    if origin is Annotated:
        return _flatten_monitor_annotation(get_args(annotation)[0])
    return (annotation,)


DATA_TYPE_MAP = {}

# maps monitor type (string) to the class of the corresponding data
DATA_TYPE_NAME_MAP = {}
for data_type in MonitorDataTypes:
    for monitor_type in _flatten_monitor_annotation(data_type.model_fields["monitor"].annotation):
        DATA_TYPE_MAP[monitor_type] = data_type
        DATA_TYPE_NAME_MAP[monitor_type.__name__] = data_type

# residuals below this are considered good fits for broadband adjoint source creation
RESIDUAL_CUTOFF_ADJOINT = 1e-6

# for adjoint source, the minimum number of FWIDTH between the center frequency and zero
NUM_ADJOINT_FWIDTH_TO_ZERO = 3
# for broadband adjoint source, the minimum number of FWIDTH to reach the lowest frequency
# that is covered by the broadband pulse
NUM_ADJOINT_FWIDTH_TO_FMIN = 0.5
# Relative tolerance for grouping numerically equivalent fixed-k plane-wave ports.
FIXED_K_GROUP_RTOL = 1e-10
# If grouped Gaussian-like source center frequencies span more than this fraction of the
# grouped center frequency, use a small multi-frequency source approximation.
GAUSSIAN_WIDE_BANDWIDTH_THRESHOLD = 0.2
PLANE_WAVE_GROUP_NUM_FREQS = 3
PLANE_WAVE_GROUP_FREQUENCY_MARGIN = 1.25
PLANE_WAVE_GROUP_MIN_FWIDTH_FRACTION = 0.1
# Largest relative error a grouped fixed-k plane wave may make, at any of its target frequencies,
# in the wave it launches toward the structure.
PLANE_WAVE_GROUP_MAX_FORWARD_ERROR = 1e-2


# the monitor-data type a typed fetch returns
_MonitorDataT = TypeVar("_MonitorDataT")


class _LazyMonitorDataMap(Mapping[str, MonitorDataType]):
    """Mapping that loads monitor data lazily by name."""

    def __init__(
        self, monitor_names: tuple[str, ...], loader: Callable[[str], MonitorDataType]
    ) -> None:
        self._monitor_names = monitor_names
        self._loader = loader

    def __getitem__(self, monitor_name: str) -> MonitorDataType:
        if monitor_name not in self._monitor_names:
            raise KeyError(monitor_name)
        return self._loader(monitor_name)

    def __contains__(self, monitor_name: object) -> bool:
        return monitor_name in self._monitor_names

    def __iter__(self) -> Iterator[str]:
        return iter(self._monitor_names)

    def __len__(self) -> int:
        return len(self._monitor_names)


class AdjointSourceInfo(Tidy3dBaseModel):
    """Stores information about the adjoint sources to pass to autograd pipeline."""

    sources: tuple[discriminated_union(SourceType), ...] = Field(
        title="Adjoint Sources",
        description="Set of processed sources to include in the adjoint simulation.",
    )

    post_norm: float | FreqDataArray = Field(
        title="Post Normalization Values",
        description="Factor to multiply the adjoint fields by after running "
        "given the adjoint source pipeline used.",
    )

    normalize_sim: bool = Field(
        title="Normalize Adjoint Simulation",
        description="Whether the adjoint simulation needs to be normalized "
        "given the adjoint source pipeline used.",
    )

    run_time: float | None = Field(
        default=None,
        title="Adjoint Run Time",
        description="Optional run time for the adjoint simulation. When ``None``, the "
        "adjoint simulation inherits the forward simulation run time, which is the case "
        "for every group a standard or spatially reduced plan produces. Only the combined "
        "temporal simulation sets this, because its synthesized pulse can outlast the "
        "forward run and would otherwise be truncated during injection.",
    )


@dataclass(frozen=True)
class _AdjointSimulationSetupResult:
    """Result of constructing adjoint simulations from traced monitor VJPs."""

    simulations: list[Simulation]
    all_sources_underflowed: bool = False


def _min_adjoint_source_amplitude(simulation: Simulation) -> float:
    """Minimum adjoint source amplitude expected to survive solver source serialization."""
    source_time_dtype = np.float64 if simulation.precision == "double" else np.float32
    return float(np.nextafter(source_time_dtype(0), source_time_dtype(1)))


def _current_dataset_magnitude(src: CustomCurrentSource) -> float:
    """Maximum absolute current amplitude stored in a custom current source dataset."""
    return float(
        max(
            np.max(np.abs(field_component.values))
            for field_component in src.current_dataset.field_components.values()
        )
    )


def _adjoint_source_dispatch_magnitude(src: SourceType) -> float:
    """Effective adjoint source magnitude after source-time and dataset amplitudes."""
    magnitude = abs(src.source_time.amplitude)
    if isinstance(src, CustomCurrentSource):
        magnitude *= _current_dataset_magnitude(src)
    return magnitude


def _is_dispatchable_adjoint_source(src: SourceType, min_amplitude: float) -> bool:
    """Whether an adjoint source magnitude is large enough to dispatch to the solver."""
    return _adjoint_source_dispatch_magnitude(src) >= min_amplitude


def _warn_skipped_adjoint_sources(num_skipped: int, min_amplitude: float) -> None:
    """Warn once if adjoint source contributions were skipped as numerically zero."""
    if not num_skipped:
        return

    log.warning(
        "Skipped %d adjoint source(s) whose effective magnitude underflows solver precision "
        "(%s). These contributions are treated as zero.",
        num_skipped,
        min_amplitude,
        log_once=True,
    )


def _filter_adjoint_sources(
    sources: list[SourceType],
    min_amplitude: float,
) -> tuple[list[SourceType], int]:
    """Drop raw adjoint sources whose effective magnitude is numerically zero."""
    filtered_sources = [
        source for source in sources if _is_dispatchable_adjoint_source(source, min_amplitude)
    ]
    return filtered_sources, len(sources) - len(filtered_sources)


def _fixed_k_forward_error(
    sample_freqs: NDArray,
    target_freqs: NDArray,
    transverse_wave_number: float,
    medium: AbstractMedium,
) -> float:
    """Worst relative error of the wave a grouped fixed-k plane wave launches, over its targets.

    The solver normalizes each frequency sample of a fixed-k plane wave to unit power and
    interpolates between the samples with a polynomial in frequency. At a fixed transverse wave
    number the tangential fields then scale as ``x**0.5`` and ``x**-0.5``, with
    ``x = eta / cos(theta)`` for s and ``x = eta * cos(theta)`` for p polarization. The wave
    launched in the source direction carries the mean of their relative interpolation errors
    (their half-difference leaks backward). ``transverse_wave_number`` is in the units of
    ``PlaneWave._fixed_in_plane_wavevector`` (frequency times refractive index).
    """
    sample_freqs = np.asarray(sample_freqs, dtype=float)
    target_freqs = np.asarray(target_freqs, dtype=float)
    center = 0.5 * (np.max(sample_freqs) + np.min(sample_freqs))
    half_span = max(0.5 * (np.max(sample_freqs) - np.min(sample_freqs)), np.finfo(float).tiny)

    def index_and_cos(freqs: NDArray) -> tuple[NDArray, NDArray]:
        index = np.real(np.sqrt(np.array([medium.eps_model(freq) for freq in freqs])))
        cos_sq = 1.0 - (transverse_wave_number / (freqs * index)) ** 2
        return index, np.sqrt(np.clip(cos_sq, 0.0, None))

    sample_index, sample_cos = index_and_cos(sample_freqs)
    target_index, target_cos = index_and_cos(target_freqs)
    # a zero real index at normal incidence gives a NaN cosine, which must fail this check too
    if not (np.all(target_cos > 0) and np.all(sample_cos > 0)):
        return np.inf

    degree = len(sample_freqs) - 1
    sample_u = (sample_freqs - center) / half_span
    target_u = (target_freqs - center) / half_span
    worst = 0.0
    for cos_power in (-1.0, 1.0):  # s polarization: eta / cos, p polarization: eta * cos
        sample_x = sample_cos**cos_power / sample_index
        target_x = target_cos**cos_power / target_index
        field_errors = []
        for field_power in (0.5, -0.5):
            coefficients = np.polyfit(sample_u, sample_x**field_power, degree)
            exact = target_x**field_power
            field_errors.append((np.polyval(coefficients, target_u) - exact) / exact)
        worst = max(worst, float(np.max(np.abs(0.5 * (field_errors[0] + field_errors[1])))))
    return worst


def _filter_adjoint_source_infos(
    adjoint_source_infos: list[AdjointSourceInfo],
    min_amplitude: float,
) -> tuple[list[AdjointSourceInfo], int]:
    """Drop adjoint sources whose effective magnitude is numerically zero."""
    filtered_infos = []
    num_skipped = 0
    for adjoint_source_info in adjoint_source_infos:
        sources = tuple(
            src
            for src in adjoint_source_info.sources
            if _is_dispatchable_adjoint_source(src, min_amplitude)
        )
        num_skipped += len(adjoint_source_info.sources) - len(sources)
        if sources:
            filtered_infos.append(adjoint_source_info.updated_copy(sources=sources))

    return filtered_infos, num_skipped


@dataclass(frozen=True)
class AdjointSourceGroup:
    """Grouped adjoint sources that share a spatial port."""

    sources: tuple[SourceType, ...]
    metadata: tuple[Any, ...] | None = None
    plane_wave_medium: AbstractMedium | None = None


class AbstractYeeGridSimulationData(AbstractSimulationData, ABC):
    """Data from an :class:`.AbstractYeeGridSimulation` involving
    electromagnetic fields on a Yee grid.

    Notes
    -----

        The ``SimulationData`` objects store a copy of the original :class:`.Simulation`:, so it can be recovered if the
        ``SimulationData`` is loaded in a new session and the :class:`.Simulation` is no longer in memory.

        More importantly, the ``SimulationData`` contains a reference to the data for each of the monitors within the
        original :class:`.Simulation`. This data can be accessed directly using the name given to the monitors initially.
    """

    @staticmethod
    def _raise_if_point_cloud_data(monitor_data: MonitorDataType, operation: str) -> None:
        """Reject structured field helpers for indexed point-cloud data."""
        if isinstance(monitor_data, PointCloudFieldData):
            data_kind = "fields"
            example_component = "Ex"
        elif isinstance(monitor_data, PointCloudPermittivityData):
            data_kind = "permittivity components"
            example_component = "eps_xx"
        else:
            return

        monitor_name = monitor_data.monitor.name
        raise DataError(
            f"'{operation}' is not supported for {type(monitor_data).__name__} because "
            f"point-cloud {data_kind} are indexed by 'index' rather than structured 'x', "
            "'y', and 'z' coordinates. Access point-cloud data directly, for example "
            f"sim_data['{monitor_name}'].{example_component}, and use "
            f"sim_data['{monitor_name}'].points for the corresponding coordinates."
        )

    def load_field_monitor(self, monitor_name: str) -> AbstractFieldData:
        """Load monitor and raise exception if not a field monitor."""
        mon_data = self[monitor_name]
        self._raise_if_point_cloud_data(mon_data, "load_field_monitor")
        if not isinstance(mon_data, AbstractFieldData):
            raise DataError(
                f"data for monitor '{monitor_name}' does not contain field data "
                f"as it is a '{type(mon_data)}'."
            )
        return mon_data

    def at_centers(self, field_monitor_name: str) -> xr.Dataset:
        """Return xarray.Dataset representation of field monitor data colocated at Yee cell centers.

        Parameters
        ----------
        field_monitor_name : str
            Name of field monitor used in the original :class:`.Simulation`.

        Returns
        -------
        xarray.Dataset
            Dataset containing all of the fields in the data interpolated to center locations on
            the Yee grid.
        """

        monitor_data = self.load_field_monitor(field_monitor_name)
        return monitor_data.at_coords(monitor_data.colocation_centers)

    def _at_boundaries(self, monitor_data: xr.Dataset) -> xr.Dataset:
        """Return xarray.Dataset representation of field monitor data colocated at Yee cell
        boundaries.

        Parameters
        ----------
        monitor_data : xr.Dataset
            Monitor data to be co-located.

        Returns
        -------
        xarray.Dataset
            Dataset containing all of the fields in the data interpolated to boundary locations on
            the Yee grid.
        """

        if monitor_data.monitor.colocate:
            # TODO: this still errors if monitor_data.colocate is allowed to be ``True`` in the
            # adjoint plugin, and the monitor data is tracked in a gradient computation. It seems
            # interpolating does something to the arrays that preserves the gradient chain.
            return monitor_data.package_colocate_results(monitor_data.field_components)

        # colocate to monitor grid boundaries
        return monitor_data.at_coords(monitor_data.colocation_boundaries)

    def at_boundaries(self, field_monitor_name: str) -> xr.Dataset:
        """Return xarray.Dataset representation of field monitor data colocated at Yee cell
        boundaries.

        Parameters
        ----------
        field_monitor_name : str
            Name of field monitor used in the original :class:`.Simulation`.

        Returns
        -------
        xarray.Dataset
            Dataset containing all of the fields in the data interpolated to boundary locations on
            the Yee grid.
        """

        # colocate to monitor grid boundaries
        return self._at_boundaries(self.load_field_monitor(field_monitor_name))

    def _get_poynting_vector(self, field_monitor_data: AbstractFieldData) -> xr.Dataset:
        """return ``xarray.Dataset`` of the Poynting vector at Yee cell centers.

        Time-domain fields give the instantaneous vector ``S = Re(E) × Re(H)``.
        Frequency-domain fields give the complex vector ``S = 1/2 E × conj(H)``.

        Only the available components are returned, e.g., if the indicated monitor doesn't include
        field component `"Ex"`, then `"Sy"` and `"Sz"` will not be calculated.

        Parameters
        ----------
        field_monitor_data: AbstractFieldData
            Field monitor data from which to extract Poynting vector.

        Returns
        -------
        xarray.DataArray
            DataArray containing the Poynting vector calculated based on the field components
            colocated at the center locations of the Yee grid.
        """
        field_dataset = self._at_boundaries(field_monitor_data)

        time_domain = isinstance(field_monitor_data, FieldTimeData)

        poynting_components = {}

        dims = "xyz"
        for axis, dim in enumerate(dims):
            dim_1 = dims[axis - 2]
            dim_2 = dims[axis - 1]

            required_components = [f + c for f in "EH" for c in (dim_1, dim_2)]
            if not all(field_cmp in field_dataset for field_cmp in required_components):
                continue

            e_1 = field_dataset.data_vars["E" + dim_1]
            e_2 = field_dataset.data_vars["E" + dim_2]
            h_1 = field_dataset.data_vars["H" + dim_1]
            h_2 = field_dataset.data_vars["H" + dim_2]
            poynting_components["S" + dim] = (
                field_data_numerics.instantaneous_poynting(e_1, e_2, h_1, h_2)
                if time_domain
                else field_data_numerics.complex_poynting(e_1, e_2, h_1, h_2)
            )

            # 2D monitors have grid correction factors that can be different from 1. For Poynting,
            # it is always the product of a primal-located field and dual-located field, so the
            # total grid correction factor is the product of the two
            grid_correction = (
                field_monitor_data.grid_dual_correction * field_monitor_data.grid_primal_correction
            )
            poynting_components["S" + dim] *= grid_correction

        return _TracedDataset(poynting_components)

    def get_poynting_vector(self, field_monitor_name: str) -> xr.Dataset:
        """return ``xarray.Dataset`` of the Poynting vector at Yee cell centers.

        Time-domain fields give the instantaneous vector ``S = Re(E) × Re(H)``.
        Frequency-domain fields give the complex vector ``S = 1/2 E × conj(H)``.

        Only the available components are returned, e.g., if the indicated monitor doesn't include
        field component `"Ex"`, then `"Sy"` and `"Sz"` will not be calculated.

        Parameters
        ----------
        field_monitor_name : str
            Name of field monitor used in the original :class:`.Simulation`.

        Returns
        -------
        xarray.DataArray
            DataArray containing the Poynting vector calculated based on the field components
            colocated at the center locations of the Yee grid.
        """
        field_monitor_data = self.load_field_monitor(field_monitor_name)
        return self._get_poynting_vector(field_monitor_data=field_monitor_data)

    def _get_scalar_field(
        self,
        field_monitor_name: str,
        field_name: str,
        val: FieldVal,
        phase: float = 0.0,
    ) -> xr.DataArray:
        """return ``xarray.DataArray`` of the scalar field of a given monitor at Yee cell centers.

        Parameters
        ----------
        field_monitor_name : str
            Name of field monitor used in the original :class:`.Simulation`.
        field_name : str
            Name of the derived field component: one of `('E', 'H', 'S', 'Sx', 'Sy', 'Sz')`.
        val : Literal['real', 'imag', 'abs', 'abs^2', 'phase'] = 'real'
            Which part of the field to plot.
        phase : float = 0.0
            Optional phase to apply to electric and magnetic fields. Poynting quantities
            are unchanged because a global field phase cancels in ``E x H*``.

        Returns
        -------
        xarray.DataArray
            DataArray containing the electric intensity of the field-like monitor.
            Data is interpolated to the center locations on Yee grid.
        """
        field_monitor_data = self.load_field_monitor(field_monitor_name)
        return self._get_scalar_field_from_data(
            field_monitor_data, field_name=field_name, val=val, phase=phase
        )

    def _get_scalar_field_from_data(
        self,
        field_monitor_data: AbstractFieldData,
        field_name: str,
        val: FieldVal,
        phase: float = 0.0,
    ) -> xr.DataArray:
        """return ``xarray.DataArray`` of the scalar field of a given monitor at Yee cell centers.

        Parameters
        ----------
        field_monitor_data : AbstractFieldData
            Field monitor data from which to extract scalar field.
        field_name : str
            Name of the derived field component: one of `('E', 'H', 'S', 'Sx', 'Sy', 'Sz')`.
        val : Literal['real', 'imag', 'abs', 'abs^2', 'phase'] = 'real'
            Which part of the field to plot.
        phase : float = 0.0
            Optional phase to apply to electric and magnetic fields. Poynting quantities
            are unchanged because a global field phase cancels in ``E x H*``.

        Returns
        -------
        xarray.DataArray
            DataArray containing the electric intensity of the field-like monitor.
            Data is interpolated to the center locations on Yee grid.
        """

        if field_name[0] == "S":
            # A global field phase cancels in E x H*, so Poynting data is unchanged.
            dataset = self._get_poynting_vector(field_monitor_data)
            if len(field_name) > 1:
                if field_name in dataset:
                    derived_data = dataset[field_name]
                    derived_data.name = field_name
                    return self._field_component_value(derived_data, val)
                raise Tidy3dKeyError(f"Poynting component {field_name} not available")
        else:
            dataset = self._at_boundaries(field_monitor_data)

        if field_name in ("E", "H", "S"):
            # Gather vector components
            required_components = [field_name + c for c in "xyz"]
            if not all(field_cmp in dataset for field_cmp in required_components):
                raise DataError(
                    f"Field monitor must contain '{field_name}x', '{field_name}y', and "
                    f"'{field_name}z' fields to compute '{field_name}'."
                )
            if field_name != "S":
                dataset = self.apply_phase(dataset[required_components], phase)
            field_components = [dataset[c] for c in required_components]

            # Apply the requested transformation
            val = val.lower()
            if val in ("real", "re"):
                derived_data = sum(f.real**2 for f in field_components) ** 0.5
                derived_data.name = f"|Re{{{field_name}}}|"

            elif val in ("imag", "im"):
                derived_data = sum(f.imag**2 for f in field_components) ** 0.5
                derived_data.name = f"|Im{{{field_name}}}|"

            elif val == "abs":
                derived_data = sum(abs(f) ** 2 for f in field_components) ** 0.5
                derived_data.name = f"|{field_name}|"

            elif val == "abs^2":
                derived_data = sum(abs(f) ** 2 for f in field_components)
                if hasattr(derived_data, "name"):
                    derived_data.name = f"|{field_name}|²"

            elif val == "phase":
                raise Tidy3dKeyError(f"Phase is not defined for complex vector {field_name}")

            else:
                raise Tidy3dKeyError(
                    f"'val' of {val} not supported. "
                    "Must be one of 'real', 'imag', 'abs', 'abs^2', or 'phase'."
                )
            return derived_data

        raise Tidy3dKeyError(
            f"Derived field name must be one of 'E', 'H', 'S', 'Sx', 'Sy', or 'Sz', received "
            f"'{field_name}'."
        )

    def _get_displacement_field_from_data(
        self,
        field_monitor_data: AbstractFieldData,
        field_name: str,
        val: FieldVal,
        phase: float = 0.0,
    ) -> xr.DataArray:
        """Return an ``xarray.DataArray`` of the displacement field ``D / epsilon_0 = eps * E``.

        Only available for :class:`.FieldStructureData`. ``'Dx'``/``'Dy'``/``'Dz'`` return the
        component on its native Yee grid (in electric-field units); ``'D'`` returns the vector
        magnitude of the three components colocated to the monitor grid boundaries.
        """
        if not isinstance(field_monitor_data, FieldStructureData):
            raise DataError(
                f"Displacement field '{field_name}' is only available for "
                "'FieldStructureMonitor' data."
            )

        if field_name in ("Dx", "Dy", "Dz"):
            field_component = getattr(field_monitor_data, field_name)
            field_component.name = field_name
            field_component = self.apply_phase(data=field_component, phase=phase)
            return self._field_component_value(field_component, val)

        # 'D' magnitude: colocate Dx/Dy/Dz onto the shared grid boundaries and combine. Reuse the
        # same ``interval_space``-aware colocation as ``absorbed_power_density`` (``_colocate_axes``)
        # so ``|D|`` lands on the same grid as the absorption/generation maps; this colocates the
        # displacement components directly, so the categorical structure-index maps are never
        # interpolated.
        colocated = field_monitor_data._colocate_axes(field_monitor_data._displacement_components())
        dataset = self.apply_phase(data=xr.Dataset(colocated), phase=phase)

        d_components = (dataset[c] for c in ("Dx", "Dy", "Dz"))
        val = val.lower()
        if val in ("real", "re"):
            derived_data = sum(f.real**2 for f in d_components) ** 0.5
            derived_data.name = "|Re{D}|"
        elif val in ("imag", "im"):
            derived_data = sum(f.imag**2 for f in d_components) ** 0.5
            derived_data.name = "|Im{D}|"
        elif val == "abs":
            derived_data = sum(abs(f) ** 2 for f in d_components) ** 0.5
            derived_data.name = "|D|"
        elif val == "abs^2":
            derived_data = sum(abs(f) ** 2 for f in d_components)
            derived_data.name = "|D|²"
        elif val == "phase":
            raise Tidy3dKeyError("Phase is not defined for complex vector 'D'.")
        else:
            raise Tidy3dKeyError(
                f"'val' of {val} not supported. "
                "Must be one of 'real', 'imag', 'abs', 'abs^2', or 'phase'."
            )
        return derived_data

    def get_intensity(self, field_monitor_name: str) -> xr.DataArray:
        """return `xarray.DataArray` of the intensity of a field monitor at Yee cell centers.

        Parameters
        ----------
        field_monitor_name : str
            Name of field monitor used in the original :class:`.Simulation`.

        Returns
        -------
        xarray.DataArray
            DataArray containing the electric intensity of the field-like monitor.
            Data is interpolated to the center locations on Yee grid.
        """
        return self._get_scalar_field(
            field_monitor_name=field_monitor_name, field_name="E", val="abs^2"
        )

    @classmethod
    def _lazy_proxy_copy_state_keys(cls) -> tuple[str, ...]:
        """Preserve selected monitor names when copying a lazy proxy."""

        return ("monitor_names",)

    @classmethod
    def _lazy_proxy_supports_selective_loading(cls, lazy_state: dict[str, Any]) -> bool:
        """Whether the lazy proxy can resolve metadata and monitor data selectively."""

        suffix = pathlib.Path(lazy_state["_lazy_fname"]).suffix
        group_path = cls._construct_group_path(lazy_state["_lazy_group_path"])
        return suffix in {".hdf5", ".h5"} and group_path == "/"

    @classmethod
    def _lazy_proxy_ensure_monitor_data_map(cls, lazy_state: dict[str, Any]) -> None:
        """Build a lazy monitor-data map without validating simulation monitor metadata."""

        if lazy_state.get("_lazy_monitor_data_map") is not None:
            return

        model_dict = cls.dict_from_file(
            fname=lazy_state["_lazy_fname"],
            group_path=cls._construct_group_path(lazy_state["_lazy_group_path"]),
            load_data_arrays=False,
        )
        data_dicts = model_dict["data"]
        stored_monitors = [data_dict["monitor"] for data_dict in data_dicts]
        data_indices = cls._selected_monitor_indices(
            stored_monitors, lazy_state.get("_lazy_monitor_names"), stored_results=True
        )
        selected_monitor_names = tuple(stored_monitors[index]["name"] for index in data_indices)
        lazy_state["_lazy_selected_monitor_names"] = selected_monitor_names
        lazy_state["_lazy_monitor_data"] = {}
        # Keep only selected monitor metadata, not the full scene.
        lazy_state["_lazy_monitor_metadata"] = {
            stored_monitors[index]["name"]: (index, data_dicts[index]) for index in data_indices
        }
        lazy_state["_lazy_monitor_data_map"] = _LazyMonitorDataMap(
            selected_monitor_names,
            lambda monitor_name: cls._lazy_proxy_load_monitor_data(lazy_state, monitor_name),
        )

    @classmethod
    def _lazy_proxy_ensure_simulation(cls, lazy_state: dict[str, Any]) -> None:
        """Load and validate simulation metadata for explicit simulation access."""

        if lazy_state.get("_lazy_simulation") is not None:
            return

        model_dict = cls.dict_from_file(
            fname=lazy_state["_lazy_fname"],
            group_path=cls._construct_group_path(lazy_state["_lazy_group_path"]),
            load_data_arrays=False,
        )
        simulation_monitors = model_dict["simulation"]["monitors"]
        simulation_indices = cls._selected_monitor_indices(
            simulation_monitors, lazy_state.get("_lazy_monitor_names")
        )
        cls._load_selected_simulation_data_arrays(
            lazy_state["_lazy_fname"], model_dict, simulation_indices
        )
        model_dict["simulation"]["monitors"] = [
            simulation_monitors[index] for index in simulation_indices
        ]

        simulation_type = cls.model_fields["simulation"].annotation
        lazy_state["_lazy_simulation"] = simulation_type.model_validate(model_dict["simulation"])

    @classmethod
    def _lazy_proxy_ensure_metadata(cls, lazy_state: dict[str, Any]) -> None:
        """Load all lazy metadata needed by legacy proxy fallbacks."""

        cls._lazy_proxy_ensure_simulation(lazy_state)
        cls._lazy_proxy_ensure_monitor_data_map(lazy_state)

    @classmethod
    def _lazy_proxy_load_monitor_data(
        cls, lazy_state: dict[str, Any], monitor_name: str
    ) -> MonitorDataType:
        """Load and cache one monitor's data without materializing the full model."""

        cls._lazy_proxy_ensure_monitor_data_map(lazy_state)
        selected_monitor_names = lazy_state["_lazy_selected_monitor_names"]
        if monitor_name not in selected_monitor_names:
            raise KeyError(monitor_name)

        loaded_monitor_data = lazy_state["_lazy_monitor_data"]
        if monitor_name not in loaded_monitor_data:
            index, data_metadata = lazy_state["_lazy_monitor_metadata"][monitor_name]
            with h5py.File(lazy_state["_lazy_fname"], "r") as f_handle:
                loaded_monitor_data[monitor_name] = cls._monitor_data_from_hdf5(
                    f_handle,
                    index,
                    data_metadata,
                    **lazy_state["_lazy_parse_obj_kwargs"],
                )
        return loaded_monitor_data[monitor_name]

    @classmethod
    def _lazy_proxy_resolve_attr(cls, proxy: Any, name: str, lazy_state: dict[str, Any]) -> Any:
        """Resolve SimulationData metadata attributes lazily without full materialization."""

        if not cls._lazy_proxy_supports_selective_loading(lazy_state):
            return _LAZY_PROXY_UNHANDLED
        if name == "simulation":
            cls._lazy_proxy_ensure_simulation(lazy_state)
            return lazy_state["_lazy_simulation"]
        if name == "monitor_data":
            cls._lazy_proxy_ensure_monitor_data_map(lazy_state)
            return lazy_state["_lazy_monitor_data_map"]
        if name == "get_monitor_by_name":
            cls._lazy_proxy_ensure_simulation(lazy_state)
            return lazy_state["_lazy_simulation"].get_monitor_by_name
        return _LAZY_PROXY_UNHANDLED

    @classmethod
    def _lazy_proxy_materialize(cls, lazy_state: dict[str, Any]) -> Self:
        """Materialize the full selected SimulationData instance for a lazy proxy."""

        return cls.from_file(
            fname=lazy_state["_lazy_fname"],
            group_path=lazy_state["_lazy_group_path"],
            lazy=False,
            monitor_names=lazy_state.get("_lazy_monitor_names"),
            **lazy_state["_lazy_parse_obj_kwargs"],
        )

    @staticmethod
    def _selected_monitor_indices(
        monitor_dicts: list[dict[str, Any]],
        monitor_names: str | list[str] | tuple[str, ...] | None,
        *,
        stored_results: bool = False,
    ) -> tuple[int, ...]:
        """Return indices of requested entries in ``monitor_dicts`` order (all for ``None``).

        Raise ``ValueError`` if a requested name is missing, identifying absent stored results
        when ``stored_results=True``. Simulation monitor indices select simulation metadata;
        stored-data monitor indices select result groups.
        """
        if monitor_names is None:
            return tuple(range(len(monitor_dicts)))
        if isinstance(monitor_names, str):
            requested_names = (monitor_names,)
        else:
            requested_names = tuple(dict.fromkeys(monitor_names))

        requested_name_set = set(requested_names)
        selected_indices = tuple(
            index
            for index, monitor_dict in enumerate(monitor_dicts)
            if monitor_dict["name"] in requested_name_set
        )
        found_names = {monitor_dicts[index]["name"] for index in selected_indices}
        missing_names = [name for name in requested_names if name not in found_names]
        if missing_names:
            missing = ", ".join(repr(name) for name in missing_names)
            detail = "have no stored results" if stored_results else "not found in simulation"
            raise ValueError(f"Monitor name(s) {detail}: {missing}.")

        return selected_indices

    @classmethod
    def _load_selected_simulation_data_arrays(
        cls, fname: PathLike, model_dict: dict[str, Any], selected_monitor_indices: tuple[int, ...]
    ) -> None:
        """Load simulation metadata arrays without loading monitor result data arrays."""

        selected_monitor_index_set = set(selected_monitor_indices)

        def should_load_path(path: str) -> bool:
            path_parts = path.strip("/").split("/")
            if not path_parts or path_parts[0] != "simulation":
                return False

            if len(path_parts) >= 3 and path_parts[1] == "monitors":
                try:
                    return int(path_parts[2]) in selected_monitor_index_set
                except ValueError:
                    return False

            return True

        cls._load_data_from_file(
            fname=fname,
            model_dict=model_dict,
            group_path="/",
            should_load_path=should_load_path,
        )

    @classmethod
    def mnt_data_from_file(
        cls, fname: PathLike, mnt_name: str, **model_validate_kwargs: Any
    ) -> MonitorDataType:
        """Loads data for a specific monitor from a .hdf5 file with data for a ``SimulationData``.

        Parameters
        ----------
        fname : PathLike
            Full path to an hdf5 file containing :class:`.SimulationData` data.
        mnt_name : str, optional
            ``.name`` of the monitor to load the data from.
        **model_validate_kwargs
            Keyword arguments passed to pydantic's ``model_validate`` method when loading model.

        Raises
        ------
        ValueError
            If the requested monitor has no stored data, even if present in the simulation.

        Returns
        -------
        :class:`MonitorData`
            Monitor data corresponding to the ``mnt_name`` type.

        Example
        -------
        >>> field_data = your_simulation_data.mnt_data_from_file(fname='folder/data.hdf5', mnt_name="field") # doctest: +SKIP
        """

        if pathlib.Path(fname).suffix not in {".hdf5", ".h5"}:
            raise ValueError("'mnt_data_from_file' only works with '.hdf5' or '.h5' files.")

        # open file and ensure it has data
        with h5py.File(fname) as f_handle:
            if "data" not in f_handle:
                raise ValueError(f"could not find data in the supplied file {fname}")

            json_string = json_string_from_hdf5(f_handle)
            json_dict = json.loads(json_string)
            stored_monitors = [data_dict["monitor"] for data_dict in json_dict["data"]]

            monitor_index = cls._selected_monitor_indices(
                stored_monitors, mnt_name, stored_results=True
            )[0]
            return cls._monitor_data_from_hdf5(
                f_handle,
                monitor_index,
                json_dict["data"][monitor_index],
                **model_validate_kwargs,
            )

    @classmethod
    def _monitor_data_from_hdf5(
        cls,
        f_handle: h5py.File,
        monitor_index: int,
        data_metadata: dict[str, Any],
        *,
        custom_decoders: list[Callable] | None = None,
        **model_validate_kwargs: Any,
    ) -> MonitorDataType:
        """Load a monitor using already parsed metadata and an open file handle."""
        if "data" not in f_handle:
            raise ValueError(f"could not find data in the supplied file {f_handle.filename}")
        monitor_dict = data_metadata["monitor"]
        monitor_index_str = str(monitor_index)
        if monitor_index_str not in f_handle["data"]:
            raise ValueError(f"No monitor with name '{monitor_dict['name']}' found in data file.")
        monitor_type_str = monitor_dict["type"]
        if monitor_type_str not in DATA_TYPE_NAME_MAP:
            raise ValueError(f"Could not find data type '{monitor_type_str}'.")
        monitor_data_type = DATA_TYPE_NAME_MAP[monitor_type_str]
        # Loading replaces placeholders in place. Keep the cached metadata untouched.
        model_dict = deepcopy(data_metadata)
        monitor_data_type._load_data_from_file(
            fname=f_handle,
            model_dict=model_dict,
            group_path=f"/data/{monitor_index_str}",
            custom_decoders=custom_decoders,
        )
        return monitor_data_type._validate_model_dict(model_dict, **model_validate_kwargs)

    @classmethod
    def from_file(
        cls,
        fname: PathLike,
        group_path: str | None = None,
        lazy: bool = False,
        on_load: Callable[[Any], None] | None = None,
        *,
        monitor_names: str | list[str] | tuple[str, ...] | None = None,
        **parse_obj_kwargs: Any,
    ) -> Self:
        """Load a SimulationData file, optionally materializing only selected monitors.

        With ``lazy=True``, the file must remain unchanged while the lazy object is in use.
        Create a new lazy object after modifying or replacing the file.

        Selected results retain their stored data order, and selected simulation monitors
        retain their simulation metadata order, independently of the requested name order.
        An empty ``monitor_names`` sequence selects no monitors or results.

        Requested names must have stored result data. A monitor present only in the simulation
        metadata raises ``ValueError`` (on access when loading lazily).
        """

        if monitor_names is None:
            return super().from_file(
                fname=fname,
                group_path=group_path,
                lazy=lazy,
                on_load=on_load,
                **parse_obj_kwargs,
            )

        monitor_names = (monitor_names,) if isinstance(monitor_names, str) else tuple(monitor_names)

        if pathlib.Path(fname).suffix not in {".hdf5", ".h5"}:
            raise ValueError("'monitor_names' only works with '.hdf5' or '.h5' files.")

        group_path = cls._construct_group_path(group_path)
        if group_path != "/":
            raise ValueError("'monitor_names' can only be used when loading the full file.")

        if lazy:
            Proxy = _make_lazy_proxy(cls, on_load=on_load)
            return Proxy(fname, group_path, parse_obj_kwargs, monitor_names=monitor_names)

        model_dict = cls.dict_from_file(fname=fname, group_path=group_path, load_data_arrays=False)
        simulation_monitors = model_dict["simulation"]["monitors"]
        simulation_indices = cls._selected_monitor_indices(simulation_monitors, monitor_names)
        data_indices = cls._selected_monitor_indices(
            [data_dict["monitor"] for data_dict in model_dict["data"]],
            monitor_names,
            stored_results=True,
        )

        selected_roots = {f"data/{index}" for index in data_indices}
        simulation_index_set = set(simulation_indices)

        def should_load_path(subpath: str) -> bool:
            normalized_subpath = subpath.strip("/")
            path_parts = normalized_subpath.split("/")
            if len(path_parts) >= 3 and path_parts[:2] == ["simulation", "monitors"]:
                try:
                    return int(path_parts[2]) in simulation_index_set
                except ValueError:
                    return False
            if not normalized_subpath.startswith("data/"):
                return True
            return any(
                normalized_subpath == selected_root
                or normalized_subpath.startswith(f"{selected_root}/")
                for selected_root in selected_roots
            )

        cls._load_data_from_file(
            fname=fname,
            model_dict=model_dict,
            group_path=group_path,
            should_load_path=should_load_path,
        )

        model_dict["simulation"]["monitors"] = [
            simulation_monitors[index] for index in simulation_indices
        ]
        model_dict["data"] = [model_dict["data"][index] for index in data_indices]

        obj = cls._validate_model_dict(model_dict, **parse_obj_kwargs)
        if on_load is not None:
            on_load(obj)
        return obj

    @staticmethod
    def apply_phase(
        data: xr.DataArray | xr.Dataset, phase: float = 0.0
    ) -> xr.DataArray | xr.Dataset:
        """Return xarray data shifted by a global phase without modifying the input.

        Parameters
        ----------
        data : xarray.DataArray or xarray.Dataset
            Complex-dtype arrays or Dataset variables are multiplied by ``exp(1j * phase)``,
            including arrays whose imaginary values are all zero. Real variables are unchanged.
        phase : float = 0.0
            Phase shift in radians.

        Returns
        -------
        xarray.DataArray or xarray.Dataset
            Phased data with the same container type, dtypes and attributes. Use this return
            value; the input is not modified. Zero phase returns the original object.

        Notes
        -----
        A nonzero phase emits one warning if the input has no complex-valued data. Mixed
        Datasets phase their complex variables without warnings for unchanged real variables.
        """
        if phase != 0.0:
            if isinstance(data, xr.Dataset):
                complex_variables = [
                    name
                    for name, variable in data.data_vars.items()
                    if np.iscomplexobj(variable.data)
                ]
                if complex_variables:
                    phased = data.copy(deep=False)
                    for name in complex_variables:
                        phased[name] = AbstractYeeGridSimulationData.apply_phase(data[name], phase)
                    return phased
            elif np.iscomplexobj(data.data):
                phase_factor = np.exp(1j * phase).astype(data.dtype)
                return data.copy(deep=False, data=data.data * phase_factor)
            log.warning(
                f"Non-zero phase of {phase} specified for real-valued data; the phase will be ignored."
            )
        return data

    def plot_field_monitor_data(
        self,
        field_monitor_data: AbstractFieldData,
        field_name: str,
        val: FieldVal = "real",
        scale: PlotScale = "lin",
        eps_alpha: float = 0.2,
        phase: float = 0.0,
        robust: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
        ax: Ax = None,
        shading: str = "flat",
        cmap: str | Colormap | None = None,
        **sel_kwargs: Any,
    ) -> Ax:
        """Plot the field data for a monitor with simulation plot overlaid.

        Parameters
        ----------
        field_monitor_data : AbstractFieldData
            Field monitor data to plot.
        field_name : str
            Name of ``field`` component to plot (eg. `'Ex'`).
            Also accepts ``'E'`` and ``'H'`` to plot the vector magnitudes of the electric and
            magnetic fields, and ``'S'`` for the Poynting vector. For
            :class:`.FieldStructureMonitor` data, also accepts the displacement components
            ``'Dx'``/``'Dy'``/``'Dz'`` (``D / epsilon_0``, in electric-field units) and ``'D'``
            for their vector magnitude.
        val : Literal['real', 'imag', 'abs', 'abs^2', 'phase'] = 'real'
            Which part of the field to plot.
        scale : Literal['lin', 'dB']
            Plot in linear or logarithmic (dB) scale.
        eps_alpha : float = 0.2
            Opacity of the structure permittivity.
            Must be between 0 and 1 (inclusive).
        phase : float = 0.0
            Optional phase (radians) to apply to the fields.
            Only has an effect on frequency-domain fields; Poynting quantities (``S``,
            ``Sx``, ``Sy``, ``Sz``) are unchanged because a global field phase cancels in
            ``E x H*``.
        robust : bool = True
            If True and vmin or vmax are absent, uses the 2nd and 98th percentiles of the data
            to compute the color limits. This helps in visualizing the field patterns especially
            in the presence of a source.
        vmin : float = None
            The lower bound of data range that the colormap covers. If ``None``, they are
            inferred from the data and other keyword arguments.
        vmax : float = None
            The upper bound of data range that the colormap covers. If ``None``, they are
            inferred from the data and other keyword arguments.
        ax : matplotlib.axes._subplots.Axes = None
            matplotlib axes to plot on, if not specified, one is created.
        shading: str = 'flat'
            Shading argument for Xarray plot method ('flat','nearest','goraud')
        cmap : Optional[Union[str, Colormap]] = None
            Colormap for visualizing the field values. ``None`` uses the default which infers it from the data.
        sel_kwargs : keyword arguments used to perform ``.sel()`` selection in the monitor data.
            These kwargs can select over the spatial dimensions (``x``, ``y``, ``z``),
            frequency or time dimensions (``f``, ``t``) or ``mode_index``, if applicable.
            For the plotting to work appropriately, the resulting data after selection must contain
            only two coordinates with len > 1.
            Furthermore, these should be spatial coordinates (``x``, ``y``, or ``z``).

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """
        self._raise_if_point_cloud_data(field_monitor_data, "plot_field")

        # get the DataArray corresponding to the monitor_name and field_name
        if field_name in ("E", "H") or field_name[0] == "S":
            # Derived fields
            field_data = self._get_scalar_field_from_data(
                field_monitor_data, field_name, val, phase=phase
            )
        elif field_name in ("D", "Dx", "Dy", "Dz"):
            # Displacement field (FieldStructureData only)
            field_data = self._get_displacement_field_from_data(
                field_monitor_data, field_name, val, phase=phase
            )
        else:
            # Direct field component (e.g. Ex)
            if field_name not in field_monitor_data.field_components:
                raise DataError(f"field_name '{field_name}' not found in data.")
            field_component = field_monitor_data.field_components[field_name]
            field_component.name = field_name
            field_component = self.apply_phase(data=field_component, phase=phase)
            field_data = self._field_component_value(field_component, val)

        if scale == "dB":
            if val == "phase":
                log.warning("Plotting phase component in log scale masks the phase sign.")
            db_factor = {
                ("S", "real"): 10,
                ("S", "imag"): 10,
                ("S", "abs"): 10,
                ("S", "abs^2"): 5,
                ("S", "phase"): 1,
                ("E", "abs^2"): 10,
                ("H", "abs^2"): 10,
                ("D", "abs^2"): 10,
            }.get((field_name[0], val), 20)
            field_data = self._apply_log_scale(field_data, vmin=vmin, db_factor=db_factor)
            field_data.name += " (dB)"
            cmap_type = "sequential"
        elif scale == "lin":
            cmap_type = (
                "cyclic"
                if val == "phase"
                else (
                    "divergent"
                    if len(field_name) == 2 and val in ("real", "imag", "re", "im")
                    else "sequential"
                )
            )
        else:
            raise SetupError(f"The scale '{scale}' is not supported for plotting field data.")

        # interp out any monitor.size==0 dimensions
        monitor = field_monitor_data.monitor
        thin_dims = {
            "xyz"[dim]: monitor.center[dim]
            for dim in range(3)
            if monitor.size[dim] == 0 and "xyz"[dim] not in sel_kwargs
        }
        for axis, pos in thin_dims.items():
            if axis not in field_data.coords:
                continue
            if field_data.coords[axis].size <= 1:
                field_data = field_data.sel(**{axis: pos}, method="nearest")
            else:
                field_data = field_data.interp(**{axis: pos}, kwargs={"bounds_error": True})

        # select the extra coordinates out of the data from user-specified kwargs
        for coord_name, coord_val in sel_kwargs.items():
            interp_val = np.array(coord_val)
            if interp_val.size == 1:
                interp_val = interp_val.item()
            if (
                field_data.coords[coord_name].size <= 1
                or coord_name == "eme_port_index"
                or coord_name == "eme_cell_index"
                or coord_name == "sweep_index"
                or coord_name == "mode_index"
            ):
                field_data = field_data.sel(**{coord_name: interp_val}, method=None)
            else:
                field_data = field_data.interp(
                    **{coord_name: interp_val}, kwargs={"bounds_error": True}
                )

        # before dropping coordinates, check if a frequency can be derived from the data that can
        # be used to plot material permittivity
        if "f" in sel_kwargs:
            freq_eps_eval = sel_kwargs["f"]
        elif "f" in field_data.coords:
            freq_eps_eval = field_data.coords["f"].values[0]
        else:
            freq_eps_eval = None

        field_data = field_data.squeeze(drop=True)
        non_scalar_coords = {name: c for name, c in field_data.coords.items() if c.size > 1}

        # assert the data is valid for plotting
        if len(non_scalar_coords) != 2:
            raise DataError(
                f"Data after selection has {len(non_scalar_coords)} coordinates "
                f"({list(non_scalar_coords.keys())}), "
                "must be 2 spatial coordinates for plotting on plane. "
                "Please add keyword arguments to `plot_field()` to select out the other coords."
            )

        spatial_coords_in_data = {
            coord_name: (coord_name in non_scalar_coords) for coord_name in "xyz"
        }

        if sum(spatial_coords_in_data.values()) != 2:
            raise DataError(
                "All coordinates in the data after selection must be spatial (x, y, z), "
                f" given {non_scalar_coords.keys()}."
            )

        # get the spatial coordinate corresponding to the plane
        planar_coord = [name for name, c in spatial_coords_in_data.items() if c is False][0]
        axis = "xyz".index(planar_coord)
        if planar_coord in field_data.coords:
            position = float(field_data.coords[planar_coord])
        else:
            position = monitor.center[axis]

        return self.plot_scalar_array(
            field_data=field_data,
            axis=axis,
            position=position,
            freq=freq_eps_eval,
            eps_alpha=eps_alpha,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
            cmap_type=cmap_type,
            ax=ax,
            shading=shading,
            cmap=cmap,
            infer_intervals=True if shading == "flat" else False,
        )

    def plot_field(
        self,
        field_monitor_name: str,
        field_name: str,
        val: FieldVal = "real",
        scale: PlotScale = "lin",
        eps_alpha: float = 0.2,
        phase: float = 0.0,
        robust: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
        ax: Ax = None,
        shading: str = "flat",
        cmap: str | Colormap | None = None,
        **sel_kwargs: Any,
    ) -> Ax:
        """Plot the field data for a monitor with simulation plot overlaid.

        Parameters
        ----------
        field_monitor_name : str
            Name of :class:`.FieldMonitor`, :class:`.FieldTimeData`, or
            :class:`~tidy3d.ModeSolverData`
            to plot.
        field_name : str
            Name of ``field`` component to plot (eg. `'Ex'`).
            Also accepts ``'E'`` and ``'H'`` to plot the vector magnitudes of the electric and
            magnetic fields, and ``'S'`` for the Poynting vector. For
            :class:`.FieldStructureMonitor` data, also accepts the displacement components
            ``'Dx'``/``'Dy'``/``'Dz'`` (``D / epsilon_0``, in electric-field units) and ``'D'``
            for their vector magnitude.
        val : Literal['real', 'imag', 'abs', 'abs^2', 'phase'] = 'real'
            Which part of the field to plot.
        scale : Literal['lin', 'dB']
            Plot in linear or logarithmic (dB) scale.
        eps_alpha : float = 0.2
            Opacity of the structure permittivity.
            Must be between 0 and 1 (inclusive).
        phase : float = 0.0
            Optional phase (radians) to apply to the fields.
            Only has an effect on frequency-domain fields; Poynting quantities (``S``,
            ``Sx``, ``Sy``, ``Sz``) are unchanged because a global field phase cancels in
            ``E x H*``.
        robust : bool = True
            If True and vmin or vmax are absent, uses the 2nd and 98th percentiles of the data
            to compute the color limits. This helps in visualizing the field patterns especially
            in the presence of a source.
        vmin : float = None
            The lower bound of data range that the colormap covers. If ``None``, they are
            inferred from the data and other keyword arguments.
        vmax : float = None
            The upper bound of data range that the colormap covers. If ``None``, they are
            inferred from the data and other keyword arguments.
        ax : matplotlib.axes._subplots.Axes = None
            matplotlib axes to plot on, if not specified, one is created.
        shading: str = 'flat'
            Shading argument for Xarray plot method ('flat','nearest','goraud')
        cmap : Optional[Union[str, Colormap]] = None
            Colormap for visualizing the field values. ``None`` uses the default which infers it from the data.
        sel_kwargs : keyword arguments used to perform ``.sel()`` selection in the monitor data.
            These kwargs can select over the spatial dimensions (``x``, ``y``, ``z``),
            frequency or time dimensions (``f``, ``t``) or ``mode_index``, if applicable.
            For the plotting to work appropriately, the resulting data after selection must contain
            only two coordinates with len > 1.
            Furthermore, these should be spatial coordinates (``x``, ``y``, or ``z``).

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """

        field_monitor_data = self.load_field_monitor(field_monitor_name)

        return self.plot_field_monitor_data(
            field_monitor_data=field_monitor_data,
            field_name=field_name,
            val=val,
            scale=scale,
            eps_alpha=eps_alpha,
            phase=phase,
            robust=robust,
            vmin=vmin,
            vmax=vmax,
            ax=ax,
            shading=shading,
            cmap=cmap,
            **sel_kwargs,
        )

    @equal_aspect
    @add_ax_if_none
    def plot_scalar_array(
        self,
        field_data: xr.DataArray,
        axis: Axis,
        position: float,
        freq: float | None = None,
        eps_alpha: float = 0.2,
        robust: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap_type: ColormapType = "divergent",
        cmap: str | Colormap | None = None,
        ax: Ax = None,
        **kwargs: Any,
    ) -> Ax:
        """Plot the field data for a monitor with simulation plot overlaid.

        Parameters
        ----------
        field_data: xr.DataArray
            DataArray with the field data to plot.
            Must be a scalar field.
        axis: Axis
            Axis normal to the plotting plane.
        position: float
            Position along the axis.
        freq: float = None
            Frequency at which the permittivity is evaluated at (if dispersive).
            By default, chooses permittivity as frequency goes to infinity.
        eps_alpha : float = 0.2
            Opacity of the structure permittivity.
            Must be between 0 and 1 (inclusive).
        robust : bool = True
            If True and vmin or vmax are absent, uses the 2nd and 98th percentiles of the data
            to compute the color limits. This helps in visualizing the field patterns especially
            in the presence of a source.
        vmin : float = None
            The lower bound of data range that the colormap covers. If `None`, they are
            inferred from the data and other keyword arguments.
        vmax : float = None
            The upper bound of data range that the colormap covers. If `None`, they are
            inferred from the data and other keyword arguments.
        cmap_type : Literal["divergent", "sequential", "cyclic"] = "divergent"
            Type of color map to use for plotting.
        cmap : Optional[Union[str, Colormap]] = None
            Colormap for visualizing the field values. ``None`` uses the default which infers it from the data. Overrides inferred colormap from `cmap_type`.
        ax : matplotlib.axes._subplots.Axes = None
            matplotlib axes to plot on, if not specified, one is created.
        **kwargs : Extra arguments to ``DataArray.plot``.

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """

        # select the cross section data
        interp_kwarg = {"xyz"[axis]: position}

        if cmap_type == "divergent":
            default_cmap = "RdBu"
            center = 0.0
            eps_reverse = False
        elif cmap_type == "sequential":
            default_cmap = "magma"
            center = False
            eps_reverse = True
        elif cmap_type == "cyclic":
            default_cmap = "twilight"
            vmin = -np.pi
            vmax = np.pi
            center = False
            eps_reverse = False
        else:
            default_cmap = None

        cmap_to_use = default_cmap if cmap is None else cmap

        # plot the field
        xy_coord_labels = list("xyz")
        xy_coord_labels.pop(axis)
        x_coord_label, y_coord_label = xy_coord_labels[0], xy_coord_labels[1]
        field_data_plot = static_dataarray_for_plot(field_data)
        field_data_plot.plot(
            ax=ax,
            x=x_coord_label,
            y=y_coord_label,
            cmap=cmap_to_use,
            vmin=vmin,
            vmax=vmax,
            robust=robust,
            center=center,
            cbar_kwargs={"label": field_data.name},
            **kwargs,
        )

        # plot the simulation epsilon
        ax = self.simulation.plot_structures_eps(
            freq=freq,
            cbar=False,
            alpha=eps_alpha,
            reverse=eps_reverse,
            ax=ax,
            **interp_kwarg,
        )

        # set the limits based on the xarray coordinates min and max
        x_coord_values = field_data_plot.coords[x_coord_label]
        y_coord_values = field_data_plot.coords[y_coord_label]
        ax.set_xlim(min(x_coord_values), max(x_coord_values))
        ax.set_ylim(min(y_coord_values), max(y_coord_values))

        return ax


class SimulationData(AbstractYeeGridSimulationData):
    """Stores data from a collection of :class:`.Monitor` objects in a :class:`.Simulation`.

    Notes
    -----

        The ``SimulationData`` objects store a copy of the original :class:`.Simulation`:, so it can be recovered if the
        ``SimulationData`` is loaded in a new session and the :class:`.Simulation` is no longer in memory.

        More importantly, the ``SimulationData`` contains a reference to the data for each of the monitors within the
        original :class:`.Simulation`. This data can be accessed directly using the name given to the monitors initially.

    Examples
    --------

    Standalone example:

    >>> import tidy3d as td
    >>> num_modes = 5
    >>> x = [-1,1,3]
    >>> y = [-2,0,2,4]
    >>> z = [-3,-1,1,3,5]
    >>> f = [2e14, 3e14]
    >>> coords = dict(x=x[:-1], y=y[:-1], z=z[:-1], f=f)
    >>> grid = td.Grid(boundaries=td.Coords(x=x, y=y, z=z))
    >>> scalar_field = td.ScalarFieldDataArray((1+1j) * np.random.random((2,3,4,2)), coords=coords)
    >>> field_monitor = td.FieldMonitor(
    ...     size=(2,4,6),
    ...     freqs=[2e14, 3e14],
    ...     name='field',
    ...     fields=['Ex'],
    ...     colocate=True,
    ... )
    >>> sim = td.Simulation(
    ...     size=(2, 4, 6),
    ...     grid_spec=td.GridSpec(wavelength=1.0),
    ...     monitors=[field_monitor],
    ...     run_time=2e-12,
    ...     sources=[
    ...         td.UniformCurrentSource(
    ...             size=(0, 0, 0),
    ...             center=(0, 0.5, 0),
    ...             polarization="Hx",
    ...             source_time=td.GaussianPulse(
    ...                 freq0=2e14,
    ...                 fwidth=4e13,
    ...             ),
    ...             current_amplitude_definition="total",
    ...         )
    ...     ],
    ... )
    >>> field_data = td.FieldData(monitor=field_monitor, Ex=scalar_field, grid_expanded=grid)
    >>> sim_data = td.SimulationData(simulation=sim, data=(field_data,))

    To save and load the :class:`SimulationData` object.

    .. code-block:: python

        sim_data.to_file(fname='path/to/file.hdf5') # Save a SimulationData object to a HDF5 file
        sim_data = SimulationData.from_file(fname='path/to/file.hdf5') # Load a SimulationData object from a HDF5 file.

    Optionally, the simulation data can be loaded in a lazy mode, which only holds a reference until a field is accessed
    or a method is applied. This is useful to save I/O operations and memory.

    .. code-block:: python

        sim_data = SimulationData.from_file(fname='path/to/file.hdf5', lazy=True) # Does not contain data until accessed.

    See Also
    --------

    **Notebooks:**
        * `Quickstart <../../notebooks/StartHere.html>`_: Usage in a basic simulation flow.
        * `Performing visualization of simulation data <../../notebooks/VizData.html>`_
        * `Advanced monitor data manipulation and visualization <../../notebooks/XarrayTutorial.html>`_

    """

    simulation: Simulation = Field(
        title="Simulation",
        description="Original :class:`.Simulation` associated with the data.",
    )

    data: tuple[discriminated_union(MonitorDataType), ...] = Field(
        title="Monitor Data",
        description="List of :class:`.MonitorData` instances "
        "associated with the monitors of the original :class:`.Simulation`.",
    )

    diverged: bool = Field(
        default=False,
        title="Diverged",
        description="A boolean flag denoting whether the simulation run diverged.",
    )

    @cached_property
    def field_decay(self) -> TimeDataArray:
        """Returns a TimeDataArray of field decay values over time steps."""
        log_str = self.log
        if log_str is None:
            raise DataError(
                "No log string in the SimulationData object, can't extract field decay."
            )

        matches = re.findall(r"- Time step\s+(\d+)\s+/.*?field decay:\s*([0-9.eE+-]+)", log_str)

        steps = [int(m[0]) for m in matches]
        decays = [float(m[1]) for m in matches]
        return TimeDataArray(decays, coords={"t": steps})

    @property
    def final_decay_value(self) -> float:
        """Returns value of the field decay at the final time step."""
        field_decay = self.field_decay
        if len(field_decay) == 0:
            log.warning("No field decay values found, using 1.0 as final decay value.")
            return 1.0
        return float(field_decay.values[-1])

    def _measured_run_duration(self) -> float | None:
        """Return the duration the simulation actually ran, from field-decay data.

        When ``final_decay_value`` shows the shutoff threshold was reached, the run
        ended near the last recorded decay check, so that step plus one check
        interval bounds the executed duration -- often well below the nominal
        ``run_time``. A run that decayed before its second check leaves a single
        record, whose step is itself the check interval. When shutoff is disabled or was never reached, the run used
        its full nominal run time. ``None`` means no usable decay record is
        available (for example, no solver log was stored).
        """
        run_time_nominal = float(self.simulation._run_time)
        if self.log is None:
            return None
        try:
            decay_steps = np.asarray(self.field_decay.coords["t"].values, dtype=float)
        except DataError:
            return None
        if decay_steps.size == 0:
            return None

        shutoff = self.simulation.shutoff
        if shutoff <= 0.0 or self.final_decay_value > shutoff:
            return run_time_nominal

        # decay checks land on multiples of their interval, so a lone record is the first
        # check and its step is the interval itself: the bound stays "last check plus one
        # interval" rather than dropping the margin for a run that shut off that early
        last_step = float(decay_steps[-1])
        check_interval = (
            float(decay_steps[-1] - decay_steps[-2]) if decay_steps.size > 1 else last_step
        )
        return min((last_step + check_interval) * self.simulation.dt, run_time_nominal)

    def source_spectrum(self, source_index: int) -> Callable:
        """Get a source normalization spectrum; unavailable for protected-medium results."""

        if has_protected_media(self.simulation):
            raise DataError(
                "Source spectra are unavailable for protected-medium results because the "
                "executed time step is not recorded."
            )

        if source_index is None or len(self.simulation.sources) == 0:
            return np.ones_like

        source = self.simulation.sources[source_index]
        source_time = source.source_time
        times = self.simulation.tmesh
        dt = self.simulation.dt

        # plug in mornitor_data frequency domain information
        def source_spectrum_fn(freqs: DataArray) -> NDArray:
            """Source amplitude as function of frequency."""
            spectrum = source_time.spectrum(times, freqs, dt)

            return source_normalization_numerics.normalized_source_spectrum(
                spectrum, amplitude=source_time.amplitude, phase=source_time.phase
            )

        return source_spectrum_fn

    def renormalize(self, normalize_index: int) -> SimulationData:
        """Return a copy of the :class:`.SimulationData` with a different source used for the
        normalization. Unavailable for protected-medium results."""

        if has_protected_media(self.simulation):
            raise DataError(
                "Renormalization is unavailable for protected-medium results because the "
                "executed time step is not recorded."
            )

        num_sources = len(self.simulation.sources)
        if normalize_index == self.simulation.normalize_index or num_sources == 0:
            # already normalized to that index
            return self.copy()

        if normalize_index and (normalize_index < 0 or normalize_index >= num_sources):
            # normalize index out of bounds for source list
            raise DataError(
                f"normalize_index {normalize_index} out of bounds for list of sources "
                f"of length {num_sources}"
            )

        def source_spectrum_fn(freqs: DataArray) -> NDArray:
            """Normalization function that also removes previous normalization if needed."""
            new_spectrum_fn = self.source_spectrum(normalize_index)
            old_spectrum_fn = self.source_spectrum(self.simulation.normalize_index)
            return new_spectrum_fn(freqs) / old_spectrum_fn(freqs)

        # Make a new monitor_data dictionary with renormalized data
        data_normalized = tuple(mnt_data.normalize(source_spectrum_fn) for mnt_data in self.data)

        simulation = self.simulation.copy(deep=False, update={"normalize_index": normalize_index})

        return self.copy(deep=False, update={"simulation": simulation, "data": data_normalized})

    def _make_adjoint_sims(
        self,
        data_vjp_paths: set[tuple],
        adjoint_monitors: list[Monitor],
    ) -> list[Simulation]:
        """Make the adjoint simulations from the original simulation and the VJP-containing data."""
        return self._make_adjoint_sims_with_result(
            data_vjp_paths=data_vjp_paths,
            adjoint_monitors=adjoint_monitors,
        ).simulations

    def _make_adjoint_sims_with_result(
        self,
        data_vjp_paths: set[tuple],
        adjoint_monitors: list[Monitor],
    ) -> _AdjointSimulationSetupResult:
        """Make adjoint simulations and report if all generated sources underflowed."""

        if not data_vjp_paths:
            return _AdjointSimulationSetupResult([])

        requested_monitor_names = {self.data[index].monitor.name for _, index, _ in data_vjp_paths}

        # generate the adjoint sources {mnt_name : list[Source]}
        sources_adj_dict = self._make_adjoint_sources(data_vjp_paths=data_vjp_paths)
        if not sources_adj_dict:
            return _AdjointSimulationSetupResult([])
        sources_generated_for_all_monitors = requested_monitor_names <= set(sources_adj_dict)

        adj_srcs = []
        for src_list in sources_adj_dict.values():
            adj_srcs += list(src_list)

        if not adj_srcs:
            return _AdjointSimulationSetupResult([])

        min_source_amplitude = _min_adjoint_source_amplitude(self.simulation)
        adj_srcs, num_skipped_before_grouping = _filter_adjoint_sources(
            adj_srcs, min_source_amplitude
        )
        if not adj_srcs:
            _warn_skipped_adjoint_sources(num_skipped_before_grouping, min_source_amplitude)
            return _AdjointSimulationSetupResult(
                [],
                all_sources_underflowed=bool(num_skipped_before_grouping)
                and sources_generated_for_all_monitors,
            )

        adjoint_source_infos = self._process_adjoint_sources(adj_srcs=adj_srcs)
        adjoint_source_infos, num_skipped_after_grouping = _filter_adjoint_source_infos(
            adjoint_source_infos, min_source_amplitude
        )
        num_skipped = num_skipped_before_grouping + num_skipped_after_grouping
        _warn_skipped_adjoint_sources(num_skipped, min_source_amplitude)

        if not adjoint_source_infos:
            return _AdjointSimulationSetupResult(
                [],
                all_sources_underflowed=bool(num_skipped) and sources_generated_for_all_monitors,
            )

        adj_sims = []
        for adjoint_source_info in adjoint_source_infos:
            adj_sims.append(
                make_adjoint_simulation(
                    simulation=self.simulation,
                    adjoint_source_info=adjoint_source_info,
                    adjoint_monitors=adjoint_monitors,
                )
            )

        log.info(f"Created {len(adj_sims)} adjoint simulations.")

        return _AdjointSimulationSetupResult(adj_sims)

    def _make_adjoint_sources(self, data_vjp_paths: set[tuple]) -> dict[str, list[SourceType]]:
        """Generate all of the non-zero sources for the adjoint simulation given the VJP data."""

        # map of index into 'self.data' to the list of datasets we need adjoint sources for
        adj_src_map = defaultdict(list)
        for _, index, dataset_name in data_vjp_paths:
            adj_src_map[index].append(dataset_name)

        # gather a dict of adjoint sources for every monitor data in the VJP that needs one
        sources_adj_all = defaultdict(list)
        for data_index, dataset_names in adj_src_map.items():
            mnt_data = self.data[data_index]
            source_kwargs = {"dataset_names": dataset_names, "fwidth": self._fwidth_adj}
            if isinstance(mnt_data, FieldData):
                source_kwargs["simulation_bounds"] = self.simulation.bounds
            sources_adj = mnt_data._make_adjoint_sources(**source_kwargs)
            sources_adj = [
                fold_adjoint_current_source_samples_outside_bounds(
                    source,
                    simulation_bounds=self.simulation.bounds,
                    num_pml_layers=self.simulation.num_pml_layers,
                )
                for source in sources_adj
            ]
            log.info(
                f"Created {len(sources_adj)} adjoint sources for monitor '{mnt_data.monitor.name}'."
            )
            if sources_adj:
                sources_adj_all[mnt_data.monitor.name] = sources_adj

        return sources_adj_all

    @property
    def _fwidth_adj(self) -> float:
        # fwidth of forward pass, try as default for adjoint
        normalize_index_fwd = self.simulation.normalize_index or 0
        return self.simulation.sources[normalize_index_fwd].source_time.fwidth

    @staticmethod
    def _adjoint_src_width_single(adj_srcs: list[SourceType]) -> list[SourceType]:
        """Ensure the adjoint source sufficiently decays before zero frequency."""
        adj_srcs_process_fwidth = []
        for adj_src in adj_srcs:
            source_time = adj_src.source_time
            freq0 = source_time._freq0

            fwidth = np.minimum(freq0 / NUM_ADJOINT_FWIDTH_TO_ZERO, source_time.fwidth)

            adj_srcs_process_fwidth.append(
                adj_src.updated_copy(source_time=source_time.updated_copy(fwidth=fwidth))
            )

        return adj_srcs_process_fwidth

    @staticmethod
    def _adjoint_port_group_hashes(
        adj_srcs: list[SourceType],
        *,
        adjust_fwidth: bool = True,
        simulation: Simulation | None = None,
    ) -> tuple[list[SourceType], list[str], list[AbstractMedium | None]]:
        """Return processed sources, port hashes, and resolved plane-wave media."""

        processed_sources = (
            SimulationData._adjoint_src_width_single(adj_srcs) if adjust_fwidth else list(adj_srcs)
        )
        min_freq_tmp_src = np.maximum(
            0,
            np.min([src.source_time._freq0 - src.source_time.fwidth for src in processed_sources]),
        )
        max_freq_tmp_src = np.max(
            [src.source_time._freq0 + src.source_time.fwidth for src in processed_sources]
        )
        tmp_src_f0 = 0.5 * (min_freq_tmp_src + max_freq_tmp_src)
        tmp_src_fwidth = max_freq_tmp_src - min_freq_tmp_src
        tmp_src_time = GaussianPulse(freq0=tmp_src_f0, fwidth=tmp_src_fwidth)
        port_hashes = []
        plane_wave_media = []
        medium_by_geometry = {}
        fixed_k_ports: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for src in processed_sources:
            hash_source = src.updated_copy(source_time=tmp_src_time)
            port_hash = hash_source._hash_self()
            medium = None
            if simulation is not None and isinstance(src, PlaneWave):
                geometry_key = (src.center, src.size)
                if geometry_key not in medium_by_geometry:
                    medium_by_geometry[geometry_key] = simulation._source_medium(src)
                medium = medium_by_geometry[geometry_key]
                wavevector = None if medium is None else src._fixed_in_plane_wavevector(medium)
                if wavevector is not None:
                    hash_source = hash_source.updated_copy(angle_theta=0.0, angle_phi=0.0)
                    base_hash = hash_source._hash_self()
                    wavevector_scale = max(np.max(np.abs(wavevector)), 1.0)
                    matching_port = next(
                        (
                            index
                            for index, reference in enumerate(fixed_k_ports[base_hash])
                            if np.allclose(
                                wavevector,
                                reference,
                                rtol=FIXED_K_GROUP_RTOL,
                                atol=FIXED_K_GROUP_RTOL
                                * max(wavevector_scale, np.max(np.abs(reference))),
                            )
                        ),
                        None,
                    )
                    if matching_port is None:
                        matching_port = len(fixed_k_ports[base_hash])
                        fixed_k_ports[base_hash].append(wavevector)
                    port_hash = f"{base_hash}:fixed_k:{matching_port}"
            port_hashes.append(port_hash)
            plane_wave_media.append(medium)
        return processed_sources, port_hashes, plane_wave_media

    @staticmethod
    def _group_adjoint_sources_by_port(
        adj_srcs: list[SourceType],
        metadata: list[Any] | None = None,
        *,
        adjust_fwidth: bool = True,
        simulation: Simulation | None = None,
    ) -> list[AdjointSourceGroup]:
        """Group sources by spatial port."""

        if not adj_srcs:
            return []
        if metadata is not None and len(metadata) != len(adj_srcs):
            raise ValueError("'metadata' must have the same length as 'adj_srcs'.")

        processed_sources, port_hashes, plane_wave_media = (
            SimulationData._adjoint_port_group_hashes(
                adj_srcs,
                adjust_fwidth=adjust_fwidth,
                simulation=simulation,
            )
        )
        grouped: dict[str, dict[str, Any]] = {}
        for index, (src, port_hash, plane_wave_medium) in enumerate(
            zip(processed_sources, port_hashes, plane_wave_media, strict=True)
        ):
            group = grouped.setdefault(
                port_hash,
                {
                    "sources": [],
                    "metadata": [] if metadata is not None else None,
                    "plane_wave_medium": plane_wave_medium,
                },
            )
            group["sources"].append(src)
            if metadata is not None:
                group["metadata"].append(metadata[index])

        return [
            AdjointSourceGroup(
                sources=tuple(group["sources"]),
                metadata=None if group["metadata"] is None else tuple(group["metadata"]),
                plane_wave_medium=group["plane_wave_medium"],
            )
            for group in grouped.values()
        ]

    def _field_source_pca_processor(self) -> FieldSourcePCAProcessor:
        """Build the processor for FieldData adjoint current-source PCA."""

        return FieldSourcePCAProcessor(
            simulation=self.simulation,
            make_broadband_source=self._make_broadband_source,
        )

    def _field_source_pca_adjoint_infos(
        self,
        adj_srcs: list[SourceType],
        *,
        min_coverage: float,
        share_decompositions: dict | None = None,
    ) -> tuple[list[AdjointSourceInfo], list[SourceType]]:
        """Build PCA source infos and return sources not handled that way."""

        processor = self._field_source_pca_processor()
        pca_infos, remaining_sources = processor.adjoint_infos(
            adj_srcs,
            share_decompositions=share_decompositions,
            min_coverage=min_coverage,
        )
        return (
            [
                AdjointSourceInfo(
                    sources=pca_info.sources,
                    post_norm=pca_info.post_norm,
                    normalize_sim=True,
                )
                for pca_info in pca_infos
            ],
            remaining_sources,
        )

    def _warn_adjoint_source_grouping_with_symmetry(self, num_groups: int) -> None:
        """Warn when separate adjoint solves may not preserve forward symmetry."""

        if np.any(np.abs(self.simulation.symmetry) > 0) and num_groups > 1:
            log.warning(
                "The adjoint simulations for this problem are being broken into "
                "multiple simulations that may not individually respect the symmetry of the "
                "initial simulation. Gradients may be unreliable and it is recommended to "
                "optimize this problem without utilizing symmetry."
            )

    def _plane_wave_group_covers_frequencies(
        self,
        adj_srcs: list[SourceType],
        plane_wave_medium: AbstractMedium | None,
    ) -> bool:
        """Whether a grouped plane wave safely covers all requested frequencies.

        Its frequency samples must span the targets without extrapolating (extrapolation toward
        the critical frequency is far less accurate than the interpolation estimate predicts),
        stay above the near-cutoff clip, and keep the launched wave within
        ``PLANE_WAVE_GROUP_MAX_FORWARD_ERROR`` at every target. The last check binds when the
        injection medium is strongly dispersive across the band.
        """
        if len(adj_srcs) <= 1 or not isinstance(adj_srcs[0], PlaneWave):
            return True

        try:
            grouped_source = self._make_broadband_source_with_medium(
                adj_srcs,
                plane_wave_medium=plane_wave_medium,
            )
        except ValidationError:
            return False
        if not isinstance(grouped_source, PlaneWave):
            return True

        target_freqs = np.array([src.source_time._freq0 for src in adj_srcs])
        source_freqs = grouped_source.frequency_grid
        target_min, target_max = np.min(target_freqs), np.max(target_freqs)
        source_min, source_max = np.min(source_freqs), np.max(source_freqs)
        if source_min > target_min * (1 + FIXED_K_GROUP_RTOL) or source_max < target_max * (
            1 - FIXED_K_GROUP_RTOL
        ):
            return False

        if plane_wave_medium is None:
            return True
        reference_k = adj_srcs[0]._fixed_in_plane_wavevector(plane_wave_medium)
        grouped_k = grouped_source._fixed_in_plane_wavevector(plane_wave_medium)
        if reference_k is None or grouped_k is None:
            return True

        wavevector_scale = max(np.max(np.abs(reference_k)), 1.0)
        if not np.allclose(
            grouped_k,
            reference_k,
            rtol=FIXED_K_GROUP_RTOL,
            atol=FIXED_K_GROUP_RTOL * wavevector_scale,
        ):
            return False

        transverse_wave_number = np.linalg.norm(reference_k)
        for freq in source_freqs:
            wave_number = float(np.real(freq * np.sqrt(plane_wave_medium.eps_model(freq))))
            if (
                CRITICAL_FREQUENCY_FACTOR * transverse_wave_number
                > (1 + FIXED_K_GROUP_RTOL) * wave_number
            ):
                return False
        forward_error = _fixed_k_forward_error(
            source_freqs, target_freqs, transverse_wave_number, plane_wave_medium
        )
        return forward_error <= PLANE_WAVE_GROUP_MAX_FORWARD_ERROR

    def _split_plane_wave_port_group(
        self,
        adj_srcs: list[SourceType],
        plane_wave_medium: AbstractMedium | None,
    ) -> list[list[int]]:
        """Split one port's sources into frequency runs that a single grouped source can serve.

        A port whose grouped source passes ``_plane_wave_group_covers_frequencies`` stays one run,
        which includes every port that is not a fixed-k plane wave. Otherwise, starting from the
        highest frequency, each tone joins the current run while the grouped source still passes
        the check; a tone that does not starts a new run. Errors grow toward a plane wave's
        critical frequency, so near-cutoff tones split off at the low end instead of sending the
        whole port to per-frequency simulations. Returns index lists into ``adj_srcs`` in their
        original order; a one-index run is its own source.
        """
        if self._plane_wave_group_covers_frequencies(adj_srcs, plane_wave_medium=plane_wave_medium):
            return [list(range(len(adj_srcs)))]

        by_descending_freq = sorted(
            range(len(adj_srcs)), key=lambda index: -adj_srcs[index].source_time._freq0
        )
        runs = [[index] for index in by_descending_freq[:1]]
        for index in by_descending_freq[1:]:
            candidate = [*runs[-1], index]
            if self._plane_wave_group_covers_frequencies(
                [adj_srcs[i] for i in candidate], plane_wave_medium=plane_wave_medium
            ):
                runs[-1] = candidate
            else:
                runs.append([index])

        num_alone = sum(len(run) == 1 for run in runs)
        if len(runs) > 1 and num_alone:
            log.warning(
                "Adjoint frequencies of one fixed-k plane-wave port (%d of them) cannot share an "
                "interpolated source with its other frequencies, usually because they lie near "
                "the critical (grazing) frequency of their diffraction order, or because the "
                "injection medium is strongly dispersive across the band. Each runs as a "
                "separate adjoint simulation.",
                num_alone,
                log_once=True,
            )
        return sorted((sorted(run) for run in runs), key=lambda run: run[0])

    def _process_adjoint_sources_standard(
        self,
        adj_srcs: list[SourceType],
        *,
        adjust_fwidth: bool = True,
    ) -> list[AdjointSourceInfo]:
        """Compute list of final sources along with a post run normalization for adj fields."""
        port_groups = self._group_adjoint_sources_by_port(
            adj_srcs,
            adjust_fwidth=adjust_fwidth,
            simulation=self.simulation,
        )
        adj_srcs_process_fwidth = [src for group in port_groups for src in group.sources]

        # Split plane-wave ports whose tones one grouped source cannot all serve. Tones split off
        # on their own join the per-frequency simulations.
        grouped_ports: list[tuple[list[SourceType], AbstractMedium | None]] = []
        split_off_sources: list[SourceType] = []
        for port_group in port_groups:
            sources = list(port_group.sources)
            runs = self._split_plane_wave_port_group(sources, port_group.plane_wave_medium)
            if len(runs) == 1:
                grouped_ports.append((sources, port_group.plane_wave_medium))
                continue
            for run in runs:
                if len(run) == 1:
                    split_off_sources.append(sources[run[0]])
                else:
                    grouped_ports.append(([sources[i] for i in run], port_group.plane_wave_medium))

        # Group sources by frequency or port, whichever gives fewer groups
        num_port_sims = len(grouped_ports) + len(
            self._adjoint_sources_by_frequency(split_off_sources)
        )
        num_unique_freqs = len(self._adjoint_sources_by_frequency(adj_srcs_process_fwidth))

        log.info(
            f"Found {len(port_groups)} spatial ports ({num_port_sims} port-grouped simulations) "
            f"and {num_unique_freqs} unique frequencies."
        )

        if num_unique_freqs <= num_port_sims:
            log.info("Grouping adjoint sources by frequency.")
            adjoint_infos = self._process_adjoint_sources_by_frequency(
                adj_srcs_process_fwidth,
                adjust_fwidth=False,
            )
        else:
            log.info("Grouping adjoint sources by port.")

            self._warn_adjoint_source_grouping_with_symmetry(num_port_sims)

            adjoint_infos = []
            for sources, plane_wave_medium in grouped_ports:
                processed_srcs, post_norm = self._process_adjoint_sources_broadband(
                    sources,
                    plane_wave_medium=plane_wave_medium,
                )
                adjoint_infos.append(
                    AdjointSourceInfo(
                        sources=processed_srcs, post_norm=post_norm, normalize_sim=True
                    )
                )
            adjoint_infos += self._process_adjoint_sources_by_frequency(
                split_off_sources,
                adjust_fwidth=False,
            )

        log.info(f"Created {len(adjoint_infos)} adjoint source groups.")
        return adjoint_infos

    @staticmethod
    def _adjoint_sources_by_frequency(
        sources: list[SourceType],
    ) -> dict[float, list[SourceType]]:
        """Group adjoint sources by center frequency, ordered by first appearance."""

        groups: dict[float, list[SourceType]] = {}
        for source in sources:
            groups.setdefault(source.source_time._freq0, []).append(source)
        return groups

    def _process_adjoint_sources_by_frequency(
        self,
        adj_srcs: list[SourceType],
        *,
        adjust_fwidth: bool = True,
    ) -> list[AdjointSourceInfo]:
        """Create one adjoint source group containing the complete source at each frequency."""

        processed_sources = (
            self._adjoint_src_width_single(adj_srcs) if adjust_fwidth else list(adj_srcs)
        )
        adjoint_infos = []
        for freq0, group in self._adjoint_sources_by_frequency(processed_sources).items():
            post_norm = xr.DataArray(data=np.array([1 + 0j]), coords={"f": [freq0]})
            adjoint_infos.append(
                AdjointSourceInfo(sources=group, post_norm=post_norm, normalize_sim=True)
            )
        return adjoint_infos

    def _pca_adjoint_infos_with_leftovers(
        self, adj_srcs: list[SourceType], *, share_decompositions: dict | None = None
    ) -> tuple[list[AdjointSourceInfo], list[AdjointSourceInfo], list[AdjointSourceInfo]]:
        """Plan the PCA reduction and return (pca, leftover-standard, baseline) infos.

        None of the three carries a run time: a separate reduced simulation injects and
        decays like a standard-grouping one, so it inherits the forward ``run_time`` and
        the solver's own shutoff ends it when its fields decay.
        """

        from tidy3d.config import config

        processed_sources = self._adjoint_src_width_single(adj_srcs)
        baseline_infos = self._process_adjoint_sources_standard(
            processed_sources,
            adjust_fwidth=False,
        )
        pca_infos, remaining_sources = self._field_source_pca_adjoint_infos(
            processed_sources,
            share_decompositions=share_decompositions,
            min_coverage=config.adjoint.field_source_pca_min_energy_coverage,
        )
        # a plan with no PCA infos is always discarded, so its leftovers never get used
        leftover_infos = (
            self._process_adjoint_sources_standard(remaining_sources, adjust_fwidth=False)
            if pca_infos and remaining_sources
            else []
        )
        return pca_infos, leftover_infos, baseline_infos

    def _process_adjoint_sources_pca(self, adj_srcs: list[SourceType]) -> list[AdjointSourceInfo]:
        """Reduce FieldData current sources with PCA when it lowers the group count."""

        pca_infos, leftover_infos, baseline_infos = self._pca_adjoint_infos_with_leftovers(adj_srcs)
        adjoint_infos = [*pca_infos, *leftover_infos]

        if not pca_infos or len(adjoint_infos) >= len(baseline_infos):
            log.info(
                "FieldData adjoint current-source PCA did not reduce the number of adjoint "
                "source groups; using standard adjoint source grouping."
            )
            return baseline_infos

        log.info(
            "Created "
            f"{len(adjoint_infos)} adjoint source groups with FieldData PCA reduction "
            f"(standard grouping would create {len(baseline_infos)})."
        )
        return adjoint_infos

    def _verified_forward_duration_for_temporal(self) -> float | None:
        """Return the verified measured forward duration, or warn and return ``None``.

        Temporal field-source reduction sizes its synthesized pulses from the duration
        the forward simulation actually ran, and its frequency-domain equivalence
        assumes the forward fields decayed. Without a readable field-decay record, or
        when the forward ended at its ``run_time`` cap without reaching the shutoff
        threshold, the reduction is skipped with a warning so a fallback pipeline
        handles the sources instead.

        This is :meth:`_measured_run_duration` under a stricter policy: it refuses those
        cases rather than falling back to the nominal run time, and says why in the log.
        """
        no_record_message = (
            "Skipping temporal field-source reduction: the forward simulation data "
            "carries no readable field-decay record, so the actually simulated duration "
            "cannot be verified."
        )
        if self.log is None:
            log.warning(no_record_message, log_once=True)
            return None
        try:
            decay_steps = np.asarray(self.field_decay.coords["t"].values, dtype=float)
        except DataError:
            log.warning(no_record_message, log_once=True)
            return None
        if decay_steps.size == 0:
            log.warning(no_record_message, log_once=True)
            return None

        shutoff = self.simulation.shutoff
        if shutoff <= 0.0:
            # a longer run cannot help here: with the criterion disabled there is no
            # decay threshold to reach, so the remedy is to enable one
            log.warning(
                "Skipping temporal field-source reduction: the forward simulation ran with "
                "its field-decay shutoff criterion disabled ('shutoff=0'), so there is no "
                "record that its fields decayed, which the synthesis assumes for its "
                "frequency-domain equivalence. Set a positive 'shutoff' on the forward "
                "simulation to use this mode.",
                log_once=True,
            )
            return None
        if self.final_decay_value > shutoff:
            log.warning(
                "Skipping temporal field-source reduction: the forward simulation did "
                f"not decay below its shutoff threshold (final field decay "
                f"{self.final_decay_value:.3g} vs threshold {shutoff:g}), so the "
                "frequency-domain adjoint data may not be converged. Consider increasing "
                "'run_time'.",
                log_once=True,
            )
            return None

        # every guard the measured duration applies has passed here, and its
        # shutoff-not-reached branch is unreachable because that case returned above, so
        # it computes exactly this window -- one definition of "how long the forward ran"
        return self._measured_run_duration()

    def _temporal_adjoint_infos(
        self, adj_srcs: list[SourceType], *, shared_decompositions: dict | None = None
    ) -> list[AdjointSourceInfo] | None:
        """Combine FieldData current sources into one synthesized temporal simulation.

        ``None`` means the synthesis was not applicable, failed its accuracy and
        amplitude gates, or the forward run's actual duration could not be verified
        from its field-decay record; the caller decides the fallback.
        """

        from tidy3d.components.autograd.field_source_temporal import (
            FieldSourceTemporalProcessor,
        )
        from tidy3d.config import config

        forward_duration = self._verified_forward_duration_for_temporal()
        if forward_duration is None:
            return None

        processor = FieldSourceTemporalProcessor(
            simulation=self.simulation,
            forward_duration=forward_duration,
        )
        info, remaining_sources = processor.adjoint_info(
            adj_srcs,
            min_coverage=config.adjoint.field_source_pca_min_energy_coverage,
            pulse_scale=config.adjoint.field_source_temporal_pulse_scale,
            max_run_time_ratio=config.adjoint.field_source_temporal_max_run_time_ratio,
            max_sources=config.adjoint.field_source_temporal_max_sources,
            spectrum_rtol=config.adjoint.field_source_temporal_spectrum_rtol,
            shared_decompositions=shared_decompositions,
        )
        if info is None:
            return None

        adjoint_infos = [
            AdjointSourceInfo(
                sources=info.sources,
                post_norm=info.post_norm,
                normalize_sim=False,
                run_time=info.run_time,
            )
        ]
        if remaining_sources:
            adjoint_infos.extend(self._process_adjoint_sources_standard(remaining_sources))
        return adjoint_infos

    def _process_adjoint_sources_temporal(
        self, adj_srcs: list[SourceType]
    ) -> list[AdjointSourceInfo]:
        """Use the combined temporal simulation, or standard grouping if it fails."""

        # the combined plan needs at least one group, so a baseline already down to one
        # cannot be beaten and the synthesis would be discarded whatever it produced
        baseline_infos = self._process_adjoint_sources_standard(adj_srcs)
        if len(baseline_infos) <= 1:
            return baseline_infos

        adjoint_infos = self._temporal_adjoint_infos(adj_srcs)
        # a partial combination still adds standard groups for whatever could not be
        # synthesized, so the combined plan is only worth running when it is smaller
        if adjoint_infos is None or len(adjoint_infos) >= len(baseline_infos):
            log.info(
                "Temporal field-source reduction did not reduce the number of adjoint "
                "source groups; using standard adjoint source grouping."
            )
            return baseline_infos
        log.info(
            f"Created {len(adjoint_infos)} adjoint source groups with temporal "
            f"field-source reduction (standard grouping would create "
            f"{len(baseline_infos)})."
        )
        return adjoint_infos

    def _process_adjoint_sources_auto(self, adj_srcs: list[SourceType]) -> list[AdjointSourceInfo]:
        """Choose between separate PCA simulations and the combined temporal one.

        The PCA plan runs first: when its total simulation count is small enough,
        separate short simulations parallelize well and skip synthesis risk. Larger
        plans attempt the single combined temporal simulation, falling back to the
        PCA-versus-standard comparison when the synthesis fails its gates.
        """

        from tidy3d.config import config

        # only this path may reach the temporal branch, so only this path collects the
        # decompositions for it; the spatial-only mode keeps skipping the projections
        # for batches its mode cap rejects
        shared_decompositions: dict = {}
        pca_infos, leftover_infos, baseline_infos = self._pca_adjoint_infos_with_leftovers(
            adj_srcs, share_decompositions=shared_decompositions
        )
        planned_infos = [*pca_infos, *leftover_infos]
        if not pca_infos or len(planned_infos) >= len(baseline_infos):
            planned_infos = baseline_infos

        if len(planned_infos) <= config.adjoint.field_source_reduction_max_separate_sims:
            log.info(
                f"Field-source reduction (auto): running {len(planned_infos)} separate "
                "adjoint simulations."
            )
            return planned_infos

        adjoint_infos = self._temporal_adjoint_infos(
            adj_srcs, shared_decompositions=shared_decompositions
        )
        # sources the synthesis could not take are still grouped normally alongside the
        # combined one, so a partial plan can be larger than the one it replaces
        if adjoint_infos is not None and len(adjoint_infos) < len(planned_infos):
            log.info(
                f"Field-source reduction (auto): combined {len(planned_infos)} planned "
                f"adjoint simulations into {len(adjoint_infos)} with temporal synthesis."
            )
            return adjoint_infos

        log.info(
            "Field-source reduction (auto): temporal synthesis unavailable or not smaller; "
            f"using {len(planned_infos)} separate adjoint simulations."
        )
        return planned_infos

    def _process_adjoint_sources(self, adj_srcs: list[SourceType]) -> list[AdjointSourceInfo]:
        """Compute final adjoint source infos, optionally reducing FieldData current sources.

        Simulation ``symmetry`` needs no special handling: FieldData adjoint sources hold
        only the stored (reduced-domain) samples, which the solver mirrors into the
        symmetry sector. Every linear combination of them, including each PCA mode with
        its own waveform, is mirrored the same way.
        """

        from tidy3d.config import config

        mode = config.adjoint.field_source_reduction_mode
        if mode == "pca":
            return self._process_adjoint_sources_pca(adj_srcs)
        if mode == "temporal":
            return self._process_adjoint_sources_temporal(adj_srcs)
        if mode == "auto":
            return self._process_adjoint_sources_auto(adj_srcs)
        return self._process_adjoint_sources_standard(adj_srcs)

    def _process_adjoint_sources_broadband(
        self,
        adj_srcs: list[SourceType],
        plane_wave_medium: AbstractMedium | None,
    ) -> tuple[list[SourceType], xr.DataArray]:
        """Process adjoint sources for the case of several sources at the same freq."""

        src_broadband = self._make_broadband_source_with_medium(
            adj_srcs=adj_srcs,
            plane_wave_medium=plane_wave_medium,
        )
        post_norm_amps = self._make_post_norm_amps(adj_srcs=adj_srcs)

        log.info(
            "Several adjoint sources, from one monitor. "
            "Only difference between them is the source time. "
            "Constructing broadband adjoint source and performing post-run normalization "
            f"of fields with {len(post_norm_amps)} frequencies."
        )

        return [src_broadband], post_norm_amps

    @staticmethod
    def _adjoint_src_width_broadband(adj_srcs: list[SourceType]) -> tuple[float, float]:
        """Find the adjoint source fwidth that sufficiently covers all adjoint frequencies."""

        adj_srcs_f0 = [adj_src.source_time._freq0 for adj_src in adj_srcs]
        middle_f0 = 0.5 * (np.max(adj_srcs_f0) + np.min(adj_srcs_f0))
        min_f0 = np.min(adj_srcs_f0)

        # width of source to sufficiently decay by zero frequency
        decay_by_f0_fwidth = middle_f0 / NUM_ADJOINT_FWIDTH_TO_ZERO
        # width of source to sufficiently cover all adjoint frequencies
        fwidth_to_min_f0 = (middle_f0 - min_f0) / NUM_ADJOINT_FWIDTH_TO_FMIN

        # log warning if the adjoint pulse width is not sufficiently decayed by zero frequency
        # which may cause some issues in the adjoint accuracy when using field sources
        if (fwidth_to_min_f0 > decay_by_f0_fwidth) and isinstance(adj_srcs[0], CustomCurrentSource):
            log.warning(
                "Adjoint source generated with a frequency spectrum that extends to or overlaps with 0 Hz. "
                "This can introduce errors into the gradient computation."
            )

        # Choose a wider pulse width in frequency especially when the min/max frequencies
        # for the broadband pulse might be very close together
        adj_src_fwidth = np.maximum(decay_by_f0_fwidth, fwidth_to_min_f0)

        return middle_f0, adj_src_fwidth

    def _make_broadband_source(self, adj_srcs: list[SourceType]) -> SourceType:
        """Make a broadband source for a set of adjoint sources."""

        source_base = adj_srcs[0]
        plane_wave_medium = (
            self.simulation._source_medium(source_base)
            if isinstance(source_base, PlaneWave)
            else None
        )
        return self._make_broadband_source_with_medium(
            adj_srcs,
            plane_wave_medium=plane_wave_medium,
        )

    def _make_broadband_source_with_medium(
        self,
        adj_srcs: list[SourceType],
        plane_wave_medium: AbstractMedium | None,
    ) -> SourceType:
        """Make a broadband source using an already resolved injection-plane medium."""

        adj_src_f0, adj_src_fwidth = self._adjoint_src_width_broadband(adj_srcs)

        source_index = self.simulation.normalize_index or 0

        src_time_base = self.simulation.sources[source_index].source_time.updated_copy(
            amplitude=1.0, phase=0.0
        )
        source_base = adj_srcs[0]

        focus_plane_wave_band = False
        if isinstance(source_base, PlaneWave) and len(adj_srcs) > 1:
            source_freqs = np.array([src.source_time._freq0 for src in adj_srcs])
            frequency_half_span = 0.5 * float(np.ptp(source_freqs))
            if frequency_half_span > 0:
                focus_plane_wave_band = True
                outer_chebyshev_node = np.cos(np.pi / (2 * PLANE_WAVE_GROUP_NUM_FREQS))
                adj_src_fwidth = max(
                    PLANE_WAVE_GROUP_MIN_FWIDTH_FRACTION * adj_src_f0,
                    PLANE_WAVE_GROUP_FREQUENCY_MARGIN
                    * frequency_half_span
                    / (CHEB_GRID_WIDTH * outer_chebyshev_node),
                )

        if focus_plane_wave_band and isinstance(src_time_base, GaussianPulse):
            source_time_kwargs = src_time_base.model_dump(exclude={"freq0", "fwidth", "type"})
            source_time = type(src_time_base).from_frequency_range(
                fmin=adj_src_f0 - adj_src_fwidth,
                fmax=adj_src_f0 + adj_src_fwidth,
                **source_time_kwargs,
            )
        else:
            source_time = src_time_base.updated_copy(freq0=adj_src_f0, fwidth=adj_src_fwidth)

        if isinstance(source_base, PlaneWave) and plane_wave_medium is not None:
            source_base = source_base._retuned_fixed_in_plane_wavevector(
                plane_wave_medium, source_time._freq0
            )

        src_broadband = source_base.updated_copy(source_time=source_time)

        # For grouped Gaussian-like sources, use a small multi-frequency approximation only
        # when the grouped source centers span more than the configured fractional threshold
        # of the broadband center frequency.
        if isinstance(src_broadband, get_args(GaussianBeamType)):
            num_freqs = 1
            if len(adj_srcs) > 1:
                src_freqs = np.array([src.source_time._freq0 for src in adj_srcs], dtype=float)
                freq_span = float(np.max(src_freqs) - np.min(src_freqs))
                if freq_span > GAUSSIAN_WIDE_BANDWIDTH_THRESHOLD * adj_src_f0:
                    num_freqs = 3
            src_broadband = src_broadband.updated_copy(num_freqs=num_freqs)

        if isinstance(src_broadband, PlaneWave) and len(adj_srcs) > 1:
            src_broadband = src_broadband.updated_copy(num_freqs=PLANE_WAVE_GROUP_NUM_FREQS)

        return src_broadband

    @staticmethod
    def _make_post_norm_amps(adj_srcs: list[SourceType]) -> xr.DataArray:
        """Make a ``DataArray`` containing the complex amplitudes to multiply with adjoint field."""

        entries = []
        for src in adj_srcs:
            src_time = src.source_time
            amp_complex = src_time.amplitude * np.exp(1j * src_time.phase)
            entries.append((src_time._freq0, amp_complex))

        entries.sort(key=lambda entry: entry[0])

        freqs = []
        amps_complex = []
        for freq, amp_complex in entries:
            if freq in freqs:
                if not np.allclose(amp_complex, amps_complex[-1], rtol=1e-12, atol=0.0):
                    raise AdjointError(
                        "Adjoint source grouping produced conflicting post-normalization values "
                        f"for frequency {freq}. Each adjoint simulation must have a unique "
                        "post-normalization value per frequency."
                    )
                continue
            freqs.append(freq)
            amps_complex.append(amp_complex)

        return xr.DataArray(np.array(amps_complex), coords={"f": freqs})

    def optical_generation(
        self,
        monitor_name: str,
        *,
        freq: float | None = None,
        temperature: float = 300.0,
        power_scale: float = 1.0,
    ) -> OpticalGenerationData:
        """Compute optical carrier generation and thermalization heat from a field-medium monitor.

        Converts the absorbed optical power recorded by a :class:`.FieldStructureMonitor` into a
        band-gap-gated carrier ``generation_rate`` and the accompanying ``thermalization_heat_rate``
        (see :class:`.OpticalGenerationData`). Band gaps are resolved from each owning structure's
        ``charge`` medium via the recorded per-component structure-ownership index, so this needs
        ``self.simulation.structures`` and is a :class:`.SimulationData` method rather than a
        :class:`.FieldStructureData` property.

        Parameters
        ----------
        monitor_name : str
            Name of the :class:`.FieldStructureMonitor` whose data to use.
        freq : Optional[float] = None
            Frequency [Hz] to evaluate. If the monitor recorded a single frequency it is used;
            otherwise ``freq`` must match a recorded frequency within a small relative tolerance.
        temperature : float = 300.0
            Temperature [K] used to evaluate the band-gap models.
        power_scale : float = 1.0
            Multiplies the absorbed power (e.g. the physical input power in W for
            source-normalized data). Caller's responsibility.

        Returns
        -------
        :class:`.OpticalGenerationData`
            Absorbed power, band-gap-gated generation rate, thermalization heat, and pair power.
        """
        return compute_optical_generation(
            self._typed_monitor_data(monitor_name, (FieldStructureData,), "optical_generation"),
            list(self.simulation.structures),
            freq=freq,
            temperature=temperature,
            power_scale=power_scale,
        )

    def per_component_optical_generation(
        self,
        monitor_name: str,
        *,
        freq: float | None = None,
        temperature: float = 300.0,
        power_scale: float = 1.0,
    ) -> dict[Literal["x", "y", "z"], OpticalGenerationData]:
        """Per-component optical generation on each native Yee grid (no colocation).

        Same physics as :meth:`optical_generation`, but returns one :class:`.OpticalGenerationData`
        per electric-field component (keys ``"x"/"y"/"z"``, each instance tagged with its
        ``component``) on that component's native grid, rather than a single colocated result.
        Colocation blends the staggered components and smears the band-gap gate at material
        interfaces; these keep the exact gated per-component values for accuracy-sensitive
        downstream use (e.g. feeding a charge solver per component). Parameters match
        :meth:`optical_generation`.
        """
        return compute_per_component_optical_generation(
            self._typed_monitor_data(
                monitor_name, (FieldStructureData,), "per_component_optical_generation"
            ),
            list(self.simulation.structures),
            freq=freq,
            temperature=temperature,
            power_scale=power_scale,
        )

    def specific_absorption_rate(self, monitor_name: str) -> ScalarFieldDataArray:
        """Point specific absorption rate ``SAR = P_abs / rho`` [W/kg] from a
        :class:`.FieldStructureMonitor`, with the mass density of each medium taken from its heat
        medium.

        As :meth:`specific_absorption_rate_from_densities`, with the ``density`` of each medium's
        :class:`.SolidMedium` or :class:`.FluidMedium`, given as ``MultiPhysicsMedium(heat=...)``
        or as the medium's ``heat_spec``.

        Parameters
        ----------
        monitor_name : str
            Name of the :class:`.FieldStructureMonitor` whose data to use.

        Returns
        -------
        :class:`.ScalarFieldDataArray`
            SAR [W/kg] over ``x``, ``y``, ``z`` and ``f``.

        Notes
        -----

            A medium that absorbs power in its volume, sampled anywhere in the monitor including
            its one-cell recording margin, must set a density in its heat medium, otherwise a
            :class:`.SetupError` is raised. For media without heat properties, pass the densities
            to :meth:`specific_absorption_rate_from_densities` instead.
        """
        return compute_specific_absorption_rate(
            self._typed_monitor_data(
                monitor_name, (FieldStructureData,), "specific_absorption_rate"
            ),
            self.simulation,
            heat_medium_densities(self.simulation),
            method_name="specific_absorption_rate",
            missing_remedy=(
                "Set a 'density' in each one's heat medium ('MultiPhysicsMedium(heat=...)'), "
                "pass the densities to 'specific_absorption_rate_from_densities', or shrink the "
                "monitor so it does not reach them."
            ),
        )

    def specific_absorption_rate_from_densities(
        self,
        monitor_name: str,
        density: Mapping[StructureMediumType, float],
    ) -> ScalarFieldDataArray:
        """Point specific absorption rate ``SAR = P_abs / rho`` [W/kg] from a
        :class:`.FieldStructureMonitor`, with the mass density of each medium given.

        Divides the absorbed power density of a :class:`.FieldStructureMonitor` by the mass
        density of the medium that owns each sample. The result is a point (unaveraged) SAR,
        colocated like :attr:`.FieldStructureData.absorbed_power_density`. To take the densities
        from the media's heat properties instead, use :meth:`specific_absorption_rate`.

        Parameters
        ----------
        monitor_name : str
            Name of the :class:`.FieldStructureMonitor` whose data to use.
        density : Mapping[medium, float]
            Mass density [kg/um^3] of each medium, keyed by the medium as the simulation holds it
            (``structure.medium``, or ``simulation.medium`` for the background); water at
            1000 kg/m^3 is ``1e-15``. Media with equal properties are one key: give them different
            ``name`` values to assign them different densities.

        Returns
        -------
        :class:`.ScalarFieldDataArray`
            SAR [W/kg] over ``x``, ``y``, ``z`` and ``f``.

        Notes
        -----

            The SAR follows the source normalization of the simulation (see the `source
            normalization <../../faq/docs/faq/How-are-results-normalized.html>`_ FAQ page). It is
            linear in the source power, so scale the result for another power, e.g. multiply it by
            the input power in W for a source normalized to 1 W.

            Each field component is divided by its own owner's density on its native Yee grid
            before the components are colocated and summed. Samples owned by the following do not
            absorb in their volume and contribute zero:

            - a structure modeled as a surface: a PEC, including an anisotropic medium with a PEC
              component, or a lossy metal under the surface impedance method;
            - a 2D material;
            - a lumped element or an automatic PEC frame;
            - a lossless medium, which needs no entry in ``density``.

            Every medium that absorbs in its volume, sampled anywhere in the monitor including its
            one-cell recording margin, needs an entry, otherwise a :class:`.SetupError` is raised,
            as it is for a key that is not a medium of the simulation.

            Near an interface the colocated value blends neighbouring samples, as
            :attr:`.FieldStructureData.absorbed_power_density` does, so the SAR is accurate to
            about one sample layer there.

            ``density`` gives one density per medium, so a voxel phantom built as a single
            :class:`.CustomMedium` has one density for all its tissues.
        """
        return compute_specific_absorption_rate(
            self._typed_monitor_data(
                monitor_name, (FieldStructureData,), "specific_absorption_rate_from_densities"
            ),
            self.simulation,
            density,
            method_name="specific_absorption_rate_from_densities",
            missing_remedy=(
                "Add each one's medium to 'density' with its density in kg/um^3, or shrink the "
                "monitor so it does not reach them."
            ),
        )

    def _typed_monitor_data(
        self, monitor_name: str, data_types: tuple[type[_MonitorDataT], ...], method_name: str
    ) -> _MonitorDataT:
        """Fetch a monitor's data by name and check that ``method_name`` accepts its type; the
        error names the monitors that record the accepted types."""
        try:
            data = self[monitor_name]
        except KeyError as exc:
            raise DataError(  # blind-chaining: ignore
                f"Monitor '{monitor_name}' not found in the simulation data."
            ) from exc
        if not isinstance(data, data_types):
            monitors = " or ".join(
                f"'{data_type.model_fields['monitor'].annotation.__name__}'"
                for data_type in data_types
            )
            raise DataError(
                f"'{method_name}' requires a {monitors}; monitor '{monitor_name}' produced "
                f"'{data.type}'."
            )
        return data

    def per_structure_loss(
        self,
        volumetric_monitor_name: str | None = None,
        surface_monitor_name: str | None = None,
    ) -> StructureLossDataArray | StructureLossTimeDataArray:
        """Total electromagnetic power loss [W] per structure and frequency, or per structure and
        time from a :class:`.FieldStructureTimeMonitor`.

        A structure the solver models as a surface (a PEC, or a :class:`.LossyMetalMedium` under
        the default surface impedance subpixel method) loses power at its surface, recorded by a
        :class:`.SurfaceFieldStructureMonitor`; any other structure (dielectrics, conductive media,
        and lossy metals solved as conductors, e.g. with ``subpixel=False``) loses it in its
        volume, recorded by a :class:`.FieldStructureMonitor`. Each structure's total is taken from
        the monitor that records its kind. Only structures sampled by a supplied monitor appear,
        and one that its own kind's monitor did not sample (not supplied, or not reaching the
        structure) is NaN, except a PEC: it loses no power, so it is 0 W whenever a supplied
        monitor samples it. At least one monitor is required; when both are given they must record
        the same ``freqs``. Volumetric integration
        uses :attr:`.FieldStructureData.per_component_absorbed_power` (not
        :attr:`.FieldStructureData.absorbed_power_density`, which colocates and would blend the
        staggered Yee grids and misattribute density near structure boundaries) times each
        sample's Yee control volume (the primal cell width along the component's own axis and the
        dual, center-to-center widths along the other two, clipped to the monitor); surface
        integration uses
        :meth:`.SurfaceFieldStructureData.surface_loss_density` times vertex-lumped area. Each
        sums its samples per recorded ``structure_index``.

        Parameters
        ----------
        volumetric_monitor_name : Optional[str] = None
            Name of the :class:`.FieldStructureMonitor` whose data to use, or of a
            :class:`.FieldStructureTimeMonitor` for the instantaneous loss over time (which cannot
            be combined with ``surface_monitor_name``). The time-domain monitor records loss only
            through a static conductivity, so a structure that carries loss or gain outside one (a
            dispersive medium with loss or gain in the simulation band, or a nonlinear medium) is
            NaN, with a warning.
        surface_monitor_name : Optional[str] = None
            Name of the :class:`.SurfaceFieldStructureMonitor` whose data to use.

        Returns
        -------
        Union[:class:`.StructureLossDataArray`, :class:`.StructureLossTimeDataArray`]
            Loss over ``f`` (or over ``t`` for a time-domain monitor) and ``structure_index``,
            where ``structure_index`` indexes ``self.simulation.structures``, ``-1`` (if
            present) is the background medium (``simulation.medium``), and ``-2`` (if present)
            collects the lumped elements and automatic PEC frames. Only owners sampled inside a
            supplied monitor appear; a lossless one has a zero total, and one not sampled by its
            own kind's monitor is NaN. ``-2`` takes its total from the volumetric monitor, which
            records the lumped elements' loss, so it is NaN without one. Surface vertices are owned
            only by PEC-like structures, so a structure that loses power in its volume may be
            absent from a surface-only result; a warning is logged when the simulation contains a
            lossy one.

        Notes
        -----

            Both monitors should cover the same geometric region; this cannot be checked or
            warned about here, so a structure only partly inside one monitor's box will
            under-count silently.

            The volumetric path requires a 3D simulation (more than one grid cell along every
            axis) and a volumetric monitor (nonzero size along every axis); otherwise a total
            power in [W] cannot be formed and a :class:`.SetupError` is raised.

            Under simulation ``symmetry``, each sample of the mirrored half, which the solver does
            not record, is attributed to the structure that owns the recorded sample it was
            expanded from. A structure lying wholly in the mirrored half therefore has no entry,
            and the loss of its mirror image includes the mirrored samples.

            A :class:`.SetupError` is also raised for a :class:`.FullyAnisotropicMedium` with
            off-diagonal conductivity: its loss has cross terms between field components that the
            recorded diagonal permittivity does not capture.

            Each recorded sample is attributed wholly to the structure that owns its Yee
            location, so where a sample's control volume straddles an interface between
            structures or a monitor face, the split between structures is accurate to about one
            sample layer; a coarser ``interval_space`` widens that layer, and subpixel-averaged
            permittivity at interface samples contributes the same way. Volumetric samples owned
            by a structure modeled as a surface are not reported: where a metal surface cuts
            through cells,
            such a sample can carry dielectric loss from the part of its Yee edge outside the
            metal, so a neighbouring dielectric's total can be short by about one sample layer
            along that surface.
        """
        field_structure = (
            self._typed_monitor_data(
                volumetric_monitor_name,
                (FieldStructureData, FieldStructureTimeData),
                "per_structure_loss",
            )
            if volumetric_monitor_name is not None
            else None
        )
        surface_field_structure = (
            self._typed_monitor_data(
                surface_monitor_name, (SurfaceFieldStructureData,), "per_structure_loss"
            )
            if surface_monitor_name is not None
            else None
        )
        return compute_per_structure_loss(
            list(self.simulation.structures),
            field_structure,
            surface_field_structure,
            self.simulation,
        )

    def _get_adjoint_data(self, structure_index: int, monitor_tag: str) -> MonitorDataType:
        """Grab the field or permittivity data for a given structure index."""

        monitor_name = adjoint_monitor_name(index=structure_index, monitor_tag=monitor_tag)
        return self[monitor_name]


def make_adjoint_simulation(
    simulation: Simulation,
    adjoint_source_info: AdjointSourceInfo,
    adjoint_monitors: list[Monitor],
) -> Simulation:
    """Construct a single adjoint simulation from processed adjoint source info."""

    sim_original = simulation

    # grab boundary conditions with flipped Bloch vectors (for adjoint)
    bc_adj = sim_original.boundary_spec.flipped_bloch_vecs

    # set the ADJ grid spec to use the same grid as sim_original for consistent meshing
    grid_spec_adj = GridSpec.from_grid(sim_original.grid)

    # only include monitors with the same freqs as the adjoint sources
    monitors = [m.updated_copy(freqs=adjoint_source_info.post_norm.f) for m in adjoint_monitors]

    # fields to update the 'fwd' simulation with to make it 'adj'
    sim_adj_update_dict = {
        "attrs": {
            key: value for key, value in sim_original.attrs.items() if key != TRACED_FIELD_KEYS_ATTR
        },
        "sources": adjoint_source_info.sources,
        "boundary_spec": bc_adj,
        "monitors": monitors,
        "post_norm": adjoint_source_info.post_norm,
        "grid_spec": grid_spec_adj,
    }

    if adjoint_source_info.normalize_sim:
        normalize_index_adj = 0
    else:
        normalize_index_adj = None

    sim_adj_update_dict["normalize_index"] = normalize_index_adj

    if adjoint_source_info.run_time is not None:
        sim_adj_update_dict["run_time"] = adjoint_source_info.run_time

    return sim_original.updated_copy(**sim_adj_update_dict)
