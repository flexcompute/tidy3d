"""Defines heat simulation data class"""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Any

import numpy as np
from flexcompute.core.validation import raise_first_error
from flexcompute.em.data.validation import validate_data_monitors_in_mesher
from pydantic import Field, model_validator
from xarray import DataArray as XrDataArray

from tidy3d._runtime import always_validate
from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.base_sim.data.sim_data import AbstractSimulationData
from tidy3d.components.data.data_array import (
    AbstractSpatialDataArray,
    CFLHistoryDataArray,
    ConvergenceHistoryDataArray,
    FreqVoltageDataArray,
    SteadyVoltageDataArray,
)
from tidy3d.components.data.utils import (
    TetrahedralGridDataset,
    TriangularGridDataset,
    UnstructuredGridDataset,
)
from tidy3d.components.tcad.data.monitor_data.mesh import VolumeMeshData
from tidy3d.components.tcad.data.types import (
    SteadyPotentialData,
    TCADMonitorDataType,
    TemperatureData,
)
from tidy3d.components.tcad.mesher import VolumeMesher
from tidy3d.components.tcad.monitors.mesh import VolumeMeshMonitor
from tidy3d.components.tcad.simulation.heat import HeatSimulation
from tidy3d.components.tcad.simulation.heat_charge import HeatChargeSimulation
from tidy3d.components.types.base import discriminated_union
from tidy3d.components.viz import add_ax_if_none, equal_aspect
from tidy3d.exceptions import DataError, Tidy3dKeyError
from tidy3d.log import log

if TYPE_CHECKING:
    from typing import Literal

    from matplotlib.colors import Colormap

    from tidy3d.compat import Self
    from tidy3d.components.data.data_array import DataArray
    from tidy3d.components.types import Ax, RealFieldVal


def _auto_sel_kwargs_for_zero_size_dims(
    monitor: Any,
    simulation: Any,
    sel_kwargs: dict,
) -> dict:
    """Find the first zero-size spatial dimension to auto-select on.

    For 2D simulations or 2D monitors producing 3D unstructured data, this detects
    which spatial dimension is collapsed and returns the appropriate sel kwarg
    so that a TetrahedralGridDataset can be sliced to a TriangularGridDataset.
    """
    for dim in range(3):
        dim_name = "xyz"[dim]
        if dim_name in sel_kwargs:
            continue
        if monitor.size[dim] == 0:
            return {dim_name: monitor.center[dim]}
        if simulation.size[dim] == 0:
            return {dim_name: simulation.center[dim]}
    return {}


def _sel_plane(field_data: Any, monitor: Any, simulation: Any, sel_kwargs: dict) -> Any:
    """Slice tetrahedral ``field_data`` along a zero-size dimension, requiring a planar result."""
    if isinstance(field_data, TetrahedralGridDataset):
        auto_sel = _auto_sel_kwargs_for_zero_size_dims(monitor, simulation, sel_kwargs)
        if auto_sel:
            field_data = field_data.sel(**auto_sel)
    if isinstance(field_data, TetrahedralGridDataset):
        raise DataError(
            "Must select a two-dimensional slice of unstructured dataset for plotting on a plane."
        )
    return field_data


def _compute_monitor_axis_limits(
    monitor: Any,
    sim_bounds: tuple,
    field_data_bounds: tuple,
    axis: int,
) -> tuple[list[float], list[float]]:
    """Compute axis limits from monitor extent clipped to simulation domain.

    Parameters
    ----------
    monitor : Monitor
        The monitor whose bounds are used for axis limits.
    sim_bounds : tuple
        The simulation domain bounds ((xmin, ymin, zmin), (xmax, ymax, zmax)).
    field_data_bounds : tuple
        The field data bounds to use as fallback for zero-size dimensions.
    axis : int
        The normal axis to exclude from the returned limits.

    Returns
    -------
    tuple
        (ax_min, ax_max) each as a 2-element list for the two tangential axes.
    """
    ax_min: list[float] = []
    ax_max: list[float] = []
    for d in range(3):
        if monitor.size[d] > 0:
            ax_min.append(max(monitor.center[d] - monitor.size[d] / 2, sim_bounds[0][d]))
            ax_max.append(min(monitor.center[d] + monitor.size[d] / 2, sim_bounds[1][d]))
        else:
            ax_min.append(field_data_bounds[0][d])
            ax_max.append(field_data_bounds[1][d])
    ax_min.pop(axis)
    ax_max.pop(axis)
    return ax_min, ax_max


class SteadyConvergenceData(Tidy3dBaseModel):
    """Convergence record of each bias point of a DC sweep on the accelerated solver.

    Example
    -------

    >>> import tidy3d as td
    >>> V = [-1, 0, 1]
    >>> converged = td.SteadyVoltageDataArray(data=[1, 1, 0], coords={"v": V})
    >>> n_iters = td.SteadyVoltageDataArray(data=[42, 38, 100], coords={"v": V})
    >>> conv = SteadyConvergenceData(converged=converged, n_iters=n_iters)
    """

    converged: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Converged",
        description="``True`` at the bias points where the nonlinear iterations converged and "
        "``False`` elsewhere. The Poisson and continuity residuals converge when they meet "
        "``ChargeToleranceSpec.rel_tol``.",
    )

    n_iters: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Nonlinear iterations",
        description="Number of nonlinear iterations at each bias point. At a bias point that "
        "did not converge it equals ``ChargeToleranceSpec.max_pseudo_steps`` when that limit "
        "was reached, and is smaller when the iterations stopped earlier. With impact "
        "ionization, or with a high-field mobility driven by the quasi-Fermi level gradient, "
        "it can reach twice that limit.",
    )

    residual_history: ConvergenceHistoryDataArray | None = Field(
        default=None,
        title="Per-pseudo-step residual trace",
        description="Residual of each equation at each nonlinear iteration and bias point. "
        "The ``'potential'``, ``'electrons'`` and ``'holes'`` components are on the scale of "
        "``ChargeToleranceSpec.rel_tol``. Dimensions are "
        "``(v, pseudo_step, component)``, where ``component`` is ``'potential'``, "
        "``'electrons'``, ``'holes'`` and, when the analysis solves the lattice temperature, "
        "``'temperature'``. Bias points with fewer iterations are padded with NaN, and "
        "``n_iters`` gives the number of valid entries.",
    )

    cfl_history: CFLHistoryDataArray | None = Field(
        default=None,
        title="Per-pseudo-step CFL trace",
        description="CFL number at each nonlinear iteration and bias point, between "
        "``ChargeToleranceSpec.cfl_min`` and ``ChargeToleranceSpec.cfl_number``. Dimensions "
        "are ``(v, pseudo_step)``, padded with NaN like ``residual_history``. Read it together "
        "with ``residual_history`` at a bias point that did not converge, as described in "
        ":ref:`charge-accelerated-solver`.",
    )


class DeviceCharacteristics(Tidy3dBaseModel):
    """Terminal characteristics of a charge simulation.

    Notes
    -----
    The DC fields are indexed by the bias ``v`` and the small-signal fields by the bias ``v``
    and the frequency ``f``. Currents are positive into the device. In 2D simulations,
    currents, capacitances and admittances are per micrometer of device depth, and resistances
    are in Ω·μm.

    The DC current-voltage data are those of the swept terminal, the terminal whose
    :class:`.VoltageBC` or :class:`.CurrentBC` holds more than one value. For a current sweep,
    ``v`` is the solved potential of that terminal. Without a sweep, the single bias point is
    that of the first current-driven terminal in ``boundary_spec`` if there is one, otherwise
    that of a terminal held at a nonzero voltage, and otherwise that of the first terminal.

    With ``symmetry`` on the simulation, the accelerated solver reports the whole device and
    the legacy solver the simulated part. The legacy solver
    (``use_accelerated_solver=False``) fills ``steady_dc_current_voltage``, the two DC
    capacitances, ``steady_dc_resistance_voltage`` and ``ac_current_voltage``, and leaves the
    other fields ``None``. It also adds the 0 V point to the DC data of a sweep that does not
    contain it, and runs the small-signal analysis at 0 V and at every bias point of the
    sweep.

    Example
    -------

    >>> import tidy3d as td
    >>> C = [0, 1, 4]
    >>> V = [-1, -0.5, 0.5]
    >>> intensities = [0.1, 1.5, 3.6]
    >>> capacitance = SteadyVoltageDataArray(data=C, coords={"v": V})
    >>> current_voltage = SteadyVoltageDataArray(data=intensities, coords={"v": V})
    >>> device_characteristics = DeviceCharacteristics(
    ...     steady_dc_hole_capacitance=capacitance,
    ...     steady_dc_current_voltage=current_voltage,
    ... )

    """

    steady_dc_hole_capacitance: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Steady DC hole capacitance",
        description="Hole capacitance of the device along the sweep, :math:`dQ_p/dV`, with "
        ":math:`Q_p = q \\int p \\, dV` over all semiconductor regions, plus the holes bound "
        "on acceptors :math:`q \\int (N_a - N_a^-) \\, dV` where a medium sets "
        "``acceptor_ionization``. The derivative is taken as in "
        ":class:`.SteadyCapacitanceData`, and needs a sweep of at least two bias points. If "
        "the total semiconductor charge does not change with bias, as in a junction between "
        "two ohmic contacts, it equals the electron capacitance. "
        "The unit is fF, or fF/μm in 2D, where multiplying by the device depth gives the "
        "capacitance of the device.",
        json_schema_extra={"units": "fF", "units_2d": "fF/um"},
    )

    steady_dc_electron_capacitance: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Steady DC electron capacitance",
        description="Electron capacitance of the device along the sweep, :math:`dQ_n/dV`, "
        "with :math:`Q_n = q \\int n \\, dV` over all semiconductor regions, plus the "
        "electrons bound on donors :math:`q \\int (N_d - N_d^+) \\, dV` where a medium sets "
        "``donor_ionization``. The derivative is taken as in "
        ":class:`.SteadyCapacitanceData`, and needs a sweep of at least two bias points. If "
        "the total semiconductor charge does not change with bias, as in a junction between "
        "two ohmic contacts, it equals the hole capacitance. "
        "The unit is fF, or fF/μm in 2D, where multiplying by the device depth gives the "
        "capacitance of the device.",
        json_schema_extra={"units": "fF", "units_2d": "fF/um"},
    )

    steady_dc_current_voltage: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Steady DC current-voltage",
        description="DC current through the swept terminal at each bias point, positive into "
        "the device. It is NaN at a bias point where the solve failed, and ``None`` when the "
        "solve failed at every bias point. On the accelerated solver a bias point that did "
        "not converge keeps its current, so check ``dc_convergence.converged``. "
        "The unit is A, or A/μm in 2D, where multiplying by the device depth gives the "
        "current of the device.",
        json_schema_extra={"units": "A", "units_2d": "A/um"},
    )

    steady_dc_resistance_voltage: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Small signal resistance",
        description="Small-signal resistance :math:`|dV/dI|` along the sweep, from central "
        "differences of ``steady_dc_current_voltage``, one-sided at the first and the last bias "
        "point. It is ``None`` when the sweep holds a single bias point. It is NaN at a bias "
        "point where the current is NaN and at the bias points next to it, and at a bias point "
        "whose difference stencil spans no voltage step. The unit is Ω, or Ω·μm in 2D, where "
        "dividing by the device depth gives the resistance of the device.",
        json_schema_extra={"units": "Ω", "units_2d": "Ω*um"},
    )

    ac_current_voltage: FreqVoltageDataArray | None = Field(
        default=None,
        title="Small-signal AC current-voltage",
        description="Complex small-signal current :math:`\\tilde{I}(v, f)` into the device at "
        "the contact of the :class:`.SSACVoltageSource`, as a function of DC bias voltage "
        "and frequency, with the :math:`e^{j\\omega t}` time convention. The admittance is "
        ":math:`Y = \\tilde{I} / \\tilde{V}`, with :math:`\\tilde{V}` the ``amplitude`` of "
        "the source, and the capacitance :math:`C = \\mathrm{Im}(Y) / (2\\pi f)`. The "
        "accelerated solver also returns them as ``ac_admittance_voltage`` and "
        "``ac_capacitance_voltage``. "
        "The unit is A, or A/μm in 2D, where multiplying by the device depth gives the "
        "current of the device.",
        json_schema_extra={"units": "A", "units_2d": "A/um"},
    )

    ac_admittance_voltage: FreqVoltageDataArray | None = Field(
        default=None,
        title="Small-signal AC admittance-voltage",
        description="Small-signal admittance :math:`Y = \\tilde{I} / \\tilde{V}` at the contact "
        "of the :class:`.SSACVoltageSource` as a function of DC bias voltage :math:`v` and "
        "frequency :math:`f`, where :math:`\\tilde{I}` is ``ac_current_voltage`` and "
        ":math:`\\tilde{V}` the ``amplitude`` of the source. "
        "Every other voltage-driven contact is held at its DC voltage and every current-driven "
        "contact is open to the small signal. It is not available on the legacy solver. "
        "The unit is S, or S/μm in 2D, where multiplying by the device depth gives the "
        "admittance of the device.",
        json_schema_extra={"units": "S", "units_2d": "S/um"},
    )

    ac_capacitance_voltage: FreqVoltageDataArray | None = Field(
        default=None,
        title="Small-signal AC capacitance-voltage",
        description="Small-signal capacitance :math:`C = \\mathrm{Im}(Y) / (2\\pi f)` as a "
        "function of DC bias voltage and frequency, where :math:`Y` is "
        "``ac_admittance_voltage``. It is NaN at :math:`f = 0`. It is not available on the "
        "legacy solver. "
        "The unit is fF, or fF/μm in 2D, where multiplying by the device depth gives the "
        "capacitance of the device.",
        json_schema_extra={"units": "fF", "units_2d": "fF/um"},
    )

    ac_photocurrent_voltage: FreqVoltageDataArray | None = Field(
        default=None,
        title="Small-signal AC photocurrent-voltage",
        description="Small-signal AC photocurrent as a function of DC bias voltage and frequency, "
        "returned by a small-signal analysis of a simulation with "
        ":class:`.DistributedGeneration`. Every :class:`.DistributedGeneration` is modulated "
        "together as :math:`G \\, (1 + m e^{j\\omega t})`, and this complex-valued data "
        ":math:`H(v, f)` is the current into the device at the contact of the "
        ":class:`.SSACVoltageSource` per unit modulation depth :math:`m`, with every "
        "voltage-driven contact held at its DC voltage and every current-driven contact open "
        "to the small signal. It does not scale with the ``amplitude`` of the "
        ":class:`.SSACVoltageSource`. The Norton equivalent of the device at that contact is "
        ":math:`H` together with ``ac_admittance_voltage``. At low "
        "frequency :math:`H` tends to the derivative of the DC current with respect to "
        ":math:`m`. It is not available on the legacy solver. "
        "The unit is A, or A/μm in 2D, where multiplying by the device depth gives the "
        "current of the device.",
        json_schema_extra={"units": "A", "units_2d": "A/um"},
    )

    ac_analysis_skipped: bool = Field(
        default=False,
        title="Small-signal analysis skipped",
        description="True when the simulation requested a small-signal analysis and the "
        "accelerated charge solver skipped it because its direct factorization did not fit in "
        "the memory of the run. The ``ac_*`` fields are then ``None``, or hold only the bias "
        "voltages solved before the skip.",
    )

    dc_convergence: SteadyConvergenceData | None = Field(
        default=None,
        title="Steady DC convergence state",
        description="Convergence record of each bias point of the DC sweep. Mask the other "
        "fields with ``dc_convergence.converged`` to drop the bias points that did not "
        "converge. ``None`` on the legacy solver.",
    )

    @model_validator(mode="after")
    def add_attrs_to_data_arrays(self) -> Self:
        """Copy context-free field metadata onto device-characteristic data arrays."""
        self._add_data_array_attrs()
        return self

    def _add_data_array_attrs(self, is_2d: bool | None = None) -> None:
        """Copy field metadata onto device-characteristic data arrays."""
        # Skip nested Tidy3dBaseModel fields -- their `attrs` is frozen.
        from tidy3d.components.data.data_array import DataArray as _DataArray

        for field_name, field_info in type(self).model_fields.items():
            data_array = getattr(self, field_name)
            if data_array is None or not isinstance(data_array, _DataArray):
                continue

            metadata = (
                field_info.json_schema_extra
                if isinstance(field_info.json_schema_extra, dict)
                else {}
            )
            units = metadata.get("units_2d" if is_2d else "units") if is_2d is not None else None
            if units is None and field_info.title is None:
                continue

            data_array = data_array.copy(deep=False)
            data_array.attrs = dict(data_array.attrs)
            if units is not None:
                data_array.attrs["units"] = units
            if field_info.title is not None:
                data_array.attrs["long_name"] = field_info.title
            object.__setattr__(self, field_name, data_array)


class AbstractHeatChargeSimulationData(AbstractSimulationData, ABC):
    """Abstract class for HeatChargeSimulation results, or VolumeMesher results."""

    simulation: HeatChargeSimulation = Field(
        title="Heat-Charge Simulation",
        description="Original :class:`.HeatChargeSimulation` associated with the data.",
    )

    @staticmethod
    def _get_field_by_name(
        monitor_data: TCADMonitorDataType, field_name: str | None = None
    ) -> DataArray:
        """Return a field data based on a monitor dataset and a specified field name."""
        if field_name is None:
            if len(monitor_data.field_components) > 1:
                raise DataError(
                    "'field_name' must be specified for datasets that store more than one field."
                )
            field_name = next(iter(monitor_data.field_components))

        if field_name not in monitor_data.field_components.keys():
            raise DataError(f"field_name '{field_name}' not found in data.")

        field = monitor_data.field_components[field_name]
        if field is None:
            raise DataError(f"Field {field_name} is empty.")

        return field

    @equal_aspect
    @add_ax_if_none
    def plot_mesh(
        self,
        monitor_name: str,
        field_name: str | None = None,
        structures_fill: bool = True,
        ax: Ax = None,
        **sel_kwargs: Any,
    ) -> Ax:
        """Plot the simulation mesh in a monitor region with structures overlaid.

        Parameters
        ----------
        monitor_name : str
            Name of :class:`~tidy3d.components.tcad.monitors.abstract.HeatChargeMonitor` to plot. Must be a monitor with the `unstructured=True` setting.
        field_name : Optional[str] = "mesh"
            Name of ``field`` component whose associated grid to plot. Not required if monitor data contains only one field.
        structures_fill : bool = True
            Whether to overlay the mesh on structures filled with color or only show structure outlines.
        ax : matplotlib.axes._subplots.Axes = None
            matplotlib axes to plot on, if not specified, one is created.
        sel_kwargs : keyword arguments used to perform ``.sel()`` selection in the monitor data.
            These kwargs can select over the spatial dimensions (``x``, ``y``, ``z``),
            or time dimension (``t``) if applicable.
            For the plotting to work appropriately, the resulting data after selection must contain
            only two coordinates with len > 1.
            Furthermore, these should be spatial coordinates (``x``, ``y``, or ``z``).

        Note
        ----
            For 3D simulations, the 2D mesh shown here would be the result of slicing the underlying unstructured tetrahedral grid with the selected plane.

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """

        monitor_data = self[monitor_name]

        if not monitor_data.monitor.unstructured:
            raise DataError("'plot_mesh' can only be used with unstructured-grid monitors.")

        field_data = self._get_field_by_name(monitor_data=monitor_data, field_name=field_name)

        if isinstance(field_data, AbstractSpatialDataArray):
            raise DataError(
                f"The data for monitor '{monitor_name}' is a line or a point, which the solver "
                "records on a Cartesian grid of its own, so there is no mesh to plot."
            )

        # do sel on unstructured data
        if len(sel_kwargs) > 0:
            field_data = field_data.sel(**sel_kwargs)

        field_data = _sel_plane(field_data, monitor_data.monitor, self.simulation, sel_kwargs)

        # compute parameters for structures plot
        axis = field_data.normal_axis
        position = field_data.normal_pos

        # compute plot bounds from field data for structures
        field_data_bounds = field_data.bounds
        min_bounds = list(field_data_bounds[0])
        max_bounds = list(field_data_bounds[1])
        min_bounds.pop(axis)
        max_bounds.pop(axis)

        # compute axis limits from monitor extent (clipped to simulation domain)
        ax_min, ax_max = _compute_monitor_axis_limits(
            monitor_data.monitor, self.simulation.bounds, field_data_bounds, axis
        )

        # select the cross section data
        interp_kwarg = {"xyz"[axis]: position}
        # plot the simulation structures first, because we don't use alpha
        ax = self.simulation.scene.plot_structures(
            ax=ax,
            fill=structures_fill,
            hlim=(min_bounds[0], max_bounds[0]),
            vlim=(min_bounds[1], max_bounds[1]),
            **interp_kwarg,
        )

        # set axis limits to monitor bounds and disable autoscaling
        ax.set_xlim(ax_min[0], ax_max[0])
        ax.set_ylim(ax_min[1], ax_max[1])
        ax.autoscale(False)

        # overlay the mesh plot (will be clipped to the set limits)
        field_data.plot(ax=ax, cmap=False, field=False, grid=True)

        return ax


class HeatChargeSimulationData(AbstractHeatChargeSimulationData):
    """Stores results of a :class:`HeatChargeSimulation`.

    Example
    -------
    >>> import tidy3d as td
    >>> import numpy as np
    >>> temp_mnt = td.TemperatureMonitor(size=(1, 2, 3), name="sample", unstructured=True)
    >>> heat_sim = HeatChargeSimulation(
    ...     size=(3.0, 3.0, 3.0),
    ...     structures=[
    ...         td.Structure(
    ...             geometry=td.Box(size=(1, 1, 1), center=(0, 0, 0)),
    ...             medium=td.Medium(
    ...                 permittivity=2.0, heat_spec=td.SolidSpec(
    ...                     conductivity=1,
    ...                     capacity=1,
    ...                 )
    ...             ),
    ...             name="box",
    ...         ),
    ...     ],
    ...     medium=td.Medium(permittivity=3.0, heat_spec=td.FluidSpec()),
    ...     grid_spec=td.UniformUnstructuredGrid(
    ...         dl=0.1, min_edges_per_circumference=15, min_edges_per_side=2
    ...     ),
    ...     sources=[td.HeatSource(rate=1, structures=["box"])],
    ...     boundary_spec=[
    ...         td.HeatChargeBoundarySpec(
    ...             placement=td.StructureBoundary(structure="box"),
    ...             condition=td.TemperatureBC(temperature=500),
    ...         )
    ...     ],
    ...     monitors=[temp_mnt],
    ... )
    >>> x = [1,2]
    >>> y = [2,3,4]
    >>> z = [3,4,5,6]
    >>> coords = dict(x=x, y=y, z=z)
    >>> temp_array = td.SpatialDataArray(300 * np.abs(np.random.random((2,3,4))), coords=coords)
    >>> temp_mnt_data = td.TemperatureData(monitor=temp_mnt, temperature=temp_array)
    >>> heat_sim_data = td.HeatChargeSimulationData(
    ...     simulation=heat_sim, data=[temp_mnt_data],
    ... )
    """

    data: tuple[discriminated_union(TCADMonitorDataType), ...] = Field(
        title="Monitor Data",
        description="List of :class:`.MonitorData` instances "
        "associated with the monitors of the original :class:`.Simulation`.",
    )

    device_characteristics: DeviceCharacteristics | None = Field(
        default=None,
        title="Device characteristics",
        description="Terminal characteristics of a charge simulation, such as the "
        "current-voltage and capacitance data. ``None`` for heat and conduction simulations.",
    )

    @model_validator(mode="after")
    @always_validate
    def add_device_characteristic_units(self) -> Self:
        """Copy dimensionality-aware units onto device-characteristic data arrays."""
        if self.device_characteristics is None:
            return self

        device_characteristics = self.device_characteristics.copy(deep=False)
        is_2d = any(size == 0 for size in self.simulation.size)
        device_characteristics._add_data_array_attrs(is_2d=is_2d)
        object.__setattr__(self, "device_characteristics", device_characteristics)
        return self

    @add_ax_if_none
    def plot_field(
        self,
        monitor_name: str,
        field_name: Literal["temperature", "potential"] | None = None,
        val: RealFieldVal = "real",
        scale: Literal["lin", "log"] = "lin",
        structures_alpha: float = 0.2,
        robust: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
        ax: Ax = None,
        cmap: str | Colormap | None = None,
        **sel_kwargs: Any,
    ) -> Ax:
        """Plot the data for a monitor with simulation structures overlaid.

        Parameters
        ----------
        monitor_name : str
            Name of :class:`~tidy3d.components.tcad.monitors.abstract.HeatChargeMonitor` to plot.
        field_name : Optional[Literal["temperature", "potential"]] = None
            Name of ``field`` component to plot (eg. `'temperature'`). Not required if monitor data contains only one field.
        val : Literal['real', 'abs', 'abs^2'] = 'real'
            Which part of the field to plot.
        scale : Literal['lin', 'log']
            Plot in linear or logarithmic scale.
        structures_alpha : float = 0.2
            Opacity of the structure property to plot (heat conductivity or electric conductivity
            depending on the type of monitor). Must be between 0 and 1 (inclusive).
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
        cmap : Optional[Union[str, Colormap]] = None
            Colormap for visualizing the field values. ``None`` uses the default which infers it from the data.
        sel_kwargs : keyword arguments used to perform ``.sel()`` selection in the monitor data.
            These kwargs can select over the spatial dimensions (``x``, ``y``, ``z``), the bias
            voltage (``voltage``), or time (``t``), whichever the data carries. A bias must be
            one the simulation solved at; it is not interpolated. For the plotting to work
            appropriately, the selection must leave two spatial coordinates with len > 1, which
            are plotted as a plane, or one, which is plotted as a line.

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """

        monitor_data = self[monitor_name]
        property_to_plot = None

        field = self._get_field_by_name(monitor_data=monitor_data, field_name=field_name)

        # forward field name to actual data so it gets displayed
        # field.name = field_name
        field_data = self._field_component_value(field, val)

        if isinstance(monitor_data, TemperatureData | VolumeMeshData):
            property_to_plot = "heat_conductivity"
        elif isinstance(monitor_data, SteadyPotentialData):
            property_to_plot = "electric_conductivity"
        else:
            raise DataError(
                f"Monitor '{monitor_name}' (type '{monitor_data.monitor.type}') is not a "
                f"supported monitor. Supported monitors are 'TemperatureData', 'SteadyPotentialData'."
            )

        if scale == "log":
            field_data = np.log10(np.abs(field_data))

        cmap_to_use = "coolwarm" if cmap is None else cmap

        # do sel on unstructured data
        # it could produce either SpatialDataArray or UnstructuredGridDatasetType
        if isinstance(field_data, UnstructuredGridDataset) and len(sel_kwargs) > 0:
            field_data = field_data.sel(**sel_kwargs)

        field_data = _sel_plane(field_data, monitor_data.monitor, self.simulation, sel_kwargs)

        if isinstance(field_data, TriangularGridDataset):
            field_data.plot(
                ax=ax,
                cmap=cmap_to_use,
                vmin=vmin,
                vmax=vmax,
                cbar_kwargs={"label": field_name},
                grid=False,
            )

            # compute parameters for structures overlay plot
            axis = field_data.normal_axis
            position = field_data.normal_pos

            # compute axis limits from monitor extent (clipped to simulation domain)
            field_data_bounds = field_data.bounds
            ax_min, ax_max = _compute_monitor_axis_limits(
                monitor_data.monitor, self.simulation.bounds, field_data_bounds, axis
            )
            min_bounds = tuple(ax_min)
            max_bounds = tuple(ax_max)

        # A two-coordinate 'sel()' on an unstructured dataset returns a line as a plain
        # 'xarray.DataArray', not a 'SpatialDataArray', so match the base class -- the 1D
        # branch below is exactly what such a result needs.
        if isinstance(field_data, XrDataArray):
            # interp out any monitor.size==0 dimensions
            monitor = self.simulation.get_monitor_by_name(monitor_name)
            thin_dims = {
                "xyz"[dim]: monitor.center[dim]
                for dim in range(3)
                if monitor.size[dim] == 0 and "xyz"[dim] not in sel_kwargs
            }
            for axis, pos in thin_dims.items():
                if field_data.coords[axis].size <= 1:
                    field_data = field_data.sel(**{axis: pos}, method="nearest")
                else:
                    field_data = field_data.interp(**{axis: pos}, kwargs={"bounds_error": True})

            # A bias is matched against the recorded ones, never interpolated: a voltage
            # between two bias points is not an operating point the solver solved at.
            if "voltage" in field_data.dims:
                field_data = monitor_data._select_voltage(
                    data=field_data, voltage=sel_kwargs.pop("voltage", None)
                )

            # select the extra coordinates out of the data from user-specified kwargs
            for coord_name, coord_val in sel_kwargs.items():
                if field_data.coords[coord_name].size <= 1:
                    field_data = field_data.sel(**{coord_name: coord_val}, method=None)
                else:
                    field_data = field_data.interp(
                        **{coord_name: coord_val}, kwargs={"bounds_error": True}
                    )

            field_data = field_data.squeeze(drop=True)
            non_scalar_coords = {name: c for name, c in field_data.coords.items() if c.size > 1}

            if len(non_scalar_coords) == 1 and set(non_scalar_coords) <= set("xyz"):
                # a 1D monitor has no plane to overlay structures on, so the line is
                # the whole figure
                field_data.plot(ax=ax, x=next(iter(non_scalar_coords)))
                ax.set_ylabel(field_name or monitor_data.field_name(val))
                ax.set_ylim(vmin, vmax)
                return ax

            if not non_scalar_coords:
                raise DataError(
                    f"The data for monitor '{monitor_name}' is a single point, which has no "
                    "spatial extent to plot. Read the value from the monitor data directly."
                )

            # assert the data is valid for plotting
            if len(non_scalar_coords) != 2:
                raise DataError(
                    f"Data after selection has {len(non_scalar_coords)} coordinates "
                    f"({list(non_scalar_coords.keys())}), "
                    "must be 2 spatial coordinates for plotting on plane. "
                    "Please add keyword arguments to 'plot_monitor_data()' to select out the other coords."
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
            position = float(field_data.coords[planar_coord])

            xy_coord_labels = list("xyz")
            xy_coord_labels.pop(axis)
            x_coord_label, y_coord_label = xy_coord_labels[0], xy_coord_labels[1]
            field_data.plot(
                ax=ax,
                x=x_coord_label,
                y=y_coord_label,
                cmap=cmap_to_use,
                vmin=vmin,
                vmax=vmax,
                robust=robust,
                cbar_kwargs={"label": field_name},
            )

            # compute plot bounds
            x_coord_values = field_data.coords[x_coord_label]
            y_coord_values = field_data.coords[y_coord_label]
            min_bounds = (min(x_coord_values), min(y_coord_values))
            max_bounds = (max(x_coord_values), max(y_coord_values))

        # select the cross section data
        interp_kwarg = {"xyz"[axis]: position}
        # plot the simulation heat/electric conductivity
        if property_to_plot is not None:
            ax = self.simulation.scene.plot_heat_charge_property(
                cbar=False,
                alpha=structures_alpha,
                ax=ax,
                property=property_to_plot,
                **interp_kwarg,
            )

        # set the limits based on the xarray coordinates min and max
        ax.set_xlim(min_bounds[0], max_bounds[0])
        ax.set_ylim(min_bounds[1], max_bounds[1])

        # both axes are spatial here, unlike the 1D branch above, which returns early
        ax.set_aspect("equal")

        return ax


class HeatSimulationData(HeatChargeSimulationData):
    """DEPRECATED: Wrapper for Heat Simulation data.

    Warning
    -------
        :class:`HeatSimulationData` is DEPRECATED.
        Consider using :class:`HeatChargeSimulationData` instead.
    """

    simulation: HeatSimulation = Field(
        title="Heat Simulation",
        description="Original :class:`~tidy3d.HeatSimulation` associated with the data.",
    )

    @model_validator(mode="before")
    @classmethod
    def issue_warning_deprecated(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Issue warning for 'HeatSimulations'."""
        log.warning(
            "'HeatSimulationData' is deprecated and will be discontinued. Use "
            "'HeatChargeSimulationData' instead"
        )
        return data


class VolumeMesherData(AbstractHeatChargeSimulationData):
    """Stores results of a :class:`VolumeMesher`.

    Example
    -------
    >>> import tidy3d as td
    >>> import numpy as np
    >>> mesh_mnt = td.VolumeMeshMonitor(size=(1, 2, 3), name="mesh")
    >>> temp_mnt = td.TemperatureMonitor(size=(1, 2, 3), name="sample", unstructured=True)
    >>> heat_sim = td.HeatChargeSimulation(
    ...     size=(3.0, 3.0, 3.0),
    ...     structures=[
    ...         td.Structure(
    ...             geometry=td.Box(size=(1, 1, 1), center=(0, 0, 0)),
    ...             medium=td.Medium(
    ...                 permittivity=2.0, heat_spec=td.SolidSpec(
    ...                     conductivity=1,
    ...                     capacity=1,
    ...                 )
    ...             ),
    ...             name="box",
    ...         ),
    ...     ],
    ...     medium=td.Medium(permittivity=3.0, heat_spec=td.FluidSpec()),
    ...     grid_spec=td.UniformUnstructuredGrid(
    ...         dl=0.1, min_edges_per_circumference=15, min_edges_per_side=2
    ...     ),
    ...     sources=[td.HeatSource(rate=1, structures=["box"])],
    ...     boundary_spec=[
    ...         td.HeatChargeBoundarySpec(
    ...             placement=td.StructureBoundary(structure="box"),
    ...             condition=td.TemperatureBC(temperature=500),
    ...         )
    ...     ],
    ...     monitors=[temp_mnt],
    ... )
    >>> tet_grid_points = td.PointDataArray(
    ...     [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ...     dims=("index", "axis"),
    ... )
    >>> tet_grid_cells = td.CellDataArray(
    ...     [[0, 1, 2, 4], [1, 2, 3, 4]],
    ...     dims=("cell_index", "vertex_index"),
    ... )
    >>> tet_grid_values = td.IndexedDataArray(
    ...     np.zeros((tet_grid_points.shape[0],)),
    ...     dims=("index",),
    ...     name="Mesh",
    ... )
    >>> tet_grid = td.TetrahedralGridDataset(
    ...     points=tet_grid_points,
    ...     cells=tet_grid_cells,
    ...     values=tet_grid_values,
    ... )
    >>> mesh_mnt_data = td.VolumeMeshData(monitor=mesh_mnt, mesh=tet_grid) # doctest: +SKIP
    >>> mesh_data = td.VolumeMesherData(simulation=heat_sim, data=[mesh_mnt_data], monitors=[mesh_mnt]) # doctest: +SKIP
    """

    monitors: tuple[VolumeMeshMonitor, ...] = Field(
        title="Monitors",
        description="List of monitors to be used for the mesher.",
    )

    data: tuple[VolumeMeshData, ...] = Field(
        title="Monitor Data",
        description="List of :class:`.MonitorData` instances "
        "associated with the monitors of the original :class:`.VolumeMesher`.",
    )

    @property
    def mesher(self) -> VolumeMesher:
        """Get the mesher associated with this mesher data."""
        return VolumeMesher(
            simulation=self.simulation,
            monitors=self.monitors,
        )

    @model_validator(mode="after")
    def data_monitors_match_sim(self) -> Self:
        """Require every data monitor to belong to the mesher."""
        raise_first_error(
            validate_data_monitors_in_mesher(
                (data.monitor.name for data in self.data),
                {monitor.name for monitor in self.monitors},
            ),
            DataError,
        )
        return self

    def get_monitor_by_name(self, name: str) -> VolumeMeshMonitor:
        """Return monitor named 'name'."""
        for monitor in self.monitors:
            if monitor.name == name:
                return monitor
        raise Tidy3dKeyError(f"No monitor named '{name}'")
