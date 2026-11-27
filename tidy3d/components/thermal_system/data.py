"""Defines the results of a Thermal System simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import Field

from tidy3d.components.base_sim.data.monitor_data import AbstractMonitorData
from tidy3d.components.base_sim.data.sim_data import AbstractSimulationData
from tidy3d.components.data.data_array import ScalarFieldTimeDataArray, SpatialDataArray
from tidy3d.components.thermal_system.monitor import ThermalSystemTemperatureMonitor
from tidy3d.components.thermal_system.simulation import ThermalSystemSimulation
from tidy3d.components.viz import add_ax_if_none
from tidy3d.constants import KELVIN
from tidy3d.exceptions import DataError

if TYPE_CHECKING:
    from matplotlib.colors import Colormap

    from tidy3d.components.types import Ax

TEMPERATURE_LABEL = "temperature (K)"


class ThermalSystemTemperatureData(AbstractMonitorData):
    """Data associated with a :class:`.ThermalSystemTemperatureMonitor`: the temperature at the
    centres of the simulation cells inside the monitor.

    Example
    -------
    >>> import numpy as np
    >>> from tidy3d import SpatialDataArray
    >>> from tidy3d.components.thermal_system.monitor import ThermalSystemTemperatureMonitor
    >>> coords = {"x": [-0.05, 0.05], "y": [-0.05, 0.05], "z": [0.0]}
    >>> temperature = SpatialDataArray(np.full((2, 2, 1), 300.0), coords=coords)
    >>> monitor = ThermalSystemTemperatureMonitor(size=(0.1, 0.1, 0), name="mid")
    >>> monitor_data = ThermalSystemTemperatureData(monitor=monitor, temperature=temperature)
    """

    monitor: ThermalSystemTemperatureMonitor = Field(
        title="Monitor",
        description="Temperature monitor associated with the data.",
    )

    temperature: SpatialDataArray | ScalarFieldTimeDataArray = Field(
        title="Temperature",
        description="Temperature at the centres of the simulation cells inside the monitor, "
        "``NaN`` in cells of a non-solid medium. Along a zero-size monitor axis, the temperature "
        "on the monitor plane. A transient simulation adds the time coordinate ``t``.",
        json_schema_extra={"units": KELVIN},
    )


class ThermalSystemSimulationData(AbstractSimulationData):
    """Stores results of a :class:`.ThermalSystemSimulation`.

    Example
    -------
    >>> import numpy as np
    >>> from tidy3d import (
    ...     Box, HeatChargeBoundarySpec, SimulationBoundary, SolidMedium, SpatialDataArray,
    ...     Structure, TemperatureBC, UniformGrid,
    ... )
    >>> from tidy3d.components.thermal_system.grid import ThermalSystemGridSpec
    >>> from tidy3d.components.thermal_system.monitor import ThermalSystemTemperatureMonitor
    >>> from tidy3d.components.thermal_system.simulation import ThermalSystemSimulation
    >>> silicon = SolidMedium(name="Si", conductivity=148e-6)
    >>> monitor = ThermalSystemTemperatureMonitor(size=(2, 2, 0), name="mid")
    >>> sim = ThermalSystemSimulation(
    ...     size=(2, 2, 1),
    ...     structures=[Structure(geometry=Box(size=(2, 2, 1)), medium=silicon, name="box")],
    ...     boundary_spec=[
    ...         HeatChargeBoundarySpec(
    ...             placement=SimulationBoundary(surfaces=["z-"]),
    ...             condition=TemperatureBC(temperature=300),
    ...         )
    ...     ],
    ...     monitors=[monitor],
    ...     grid_spec=ThermalSystemGridSpec(
    ...         grid_x=UniformGrid(dl=1),
    ...         grid_y=UniformGrid(dl=1),
    ...         grid_z=UniformGrid(dl=1),
    ...     ),
    ... )
    >>> coords = {"x": [-0.5, 0.5], "y": [-0.5, 0.5], "z": [0.0]}
    >>> temperature = SpatialDataArray(np.full((2, 2, 1), 300.0), coords=coords)
    >>> sim_data = ThermalSystemSimulationData(
    ...     simulation=sim,
    ...     data=[ThermalSystemTemperatureData(monitor=monitor, temperature=temperature)],
    ... )
    """

    simulation: ThermalSystemSimulation = Field(
        title="Thermal System Simulation",
        description="Original :class:`.ThermalSystemSimulation` associated with the data.",
    )

    data: tuple[ThermalSystemTemperatureData, ...] = Field(
        title="Monitor Data",
        description="List of :class:`.ThermalSystemTemperatureData` instances associated with the "
        "monitors of the original :class:`.ThermalSystemSimulation`.",
    )

    @add_ax_if_none
    def plot_field(
        self,
        monitor_name: str,
        structures_alpha: float = 0.2,
        robust: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
        ax: Ax = None,
        cmap: str | Colormap | None = None,
        **sel_kwargs: Any,
    ) -> Ax:
        """Plot the temperature of a monitor with simulation structures overlaid.

        Parameters
        ----------
        monitor_name : str
            Name of :class:`.ThermalSystemTemperatureMonitor` to plot.
        structures_alpha : float = 0.2
            Opacity of the heat conductivity of the structures. Must be between 0 and 1
            (inclusive).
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
            Colormap for visualizing the temperature. ``None`` uses ``"coolwarm"``.
        sel_kwargs : keyword arguments used to perform ``.sel()`` selection in the monitor data.
            These kwargs can select over the spatial dimensions (``x``, ``y``, ``z``) or the time
            (``t``) of a transient simulation. A recorded coordinate selects its samples; a value
            between recorded coordinates is interpolated. For the plotting to work appropriately, the selection must leave two
            spatial coordinates with len > 1, which are plotted as a plane, or one, which is
            plotted as a line.

        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """
        # Roadmap:
        #   1) select the requested coordinates
        #   2) a line is the whole figure
        #   3) a plane is drawn over the heat conductivity of the structures
        # 1) A recorded coordinate, or a coordinate recorded once, is matched exactly, so a
        #    sample beside a non-solid (NaN) cell keeps its value; any other is interpolated,
        #    and a value outside the recorded range is an error. A coordinate left with one
        #    value stays as a scalar coordinate, which places the plane below.
        temperature = self[monitor_name].temperature
        for coord_name, coord_val in sel_kwargs.items():
            recorded = temperature.coords[coord_name]
            if recorded.size <= 1 or np.isin(coord_val, recorded).all():
                temperature = temperature.sel(**{coord_name: coord_val})
            else:
                temperature = temperature.interp(
                    **{coord_name: coord_val}, kwargs={"bounds_error": True}
                )
        temperature = temperature.squeeze()
        dims = temperature.dims
        if not (1 <= len(dims) <= 2 and set(dims) <= set("xyz")):
            raise DataError(
                f"The selected data of monitor '{monitor_name}' varies along {list(dims)}; "
                "select coordinates with keyword arguments to 'plot_field()' so that one or two "
                "of 'x', 'y', 'z' remain."
            )

        # 2) A line has no plane to overlay structures on.
        if len(dims) == 1:
            temperature.plot(ax=ax, x=dims[0])
            ax.set_ylabel(TEMPERATURE_LABEL)
            ax.set_ylim(vmin, vmax)
            return ax

        # 3) The plane's axes in xyz order, its normal and the normal's position.
        x_coord_label, y_coord_label = (axis for axis in "xyz" if axis in dims)
        (normal,) = set("xyz") - set(dims)
        temperature.plot(
            ax=ax,
            x=x_coord_label,
            y=y_coord_label,
            cmap="coolwarm" if cmap is None else cmap,
            vmin=vmin,
            vmax=vmax,
            robust=robust,
            cbar_kwargs={"label": TEMPERATURE_LABEL},
        )
        ax = self.simulation.scene.plot_heat_charge_property(
            cbar=False,
            alpha=structures_alpha,
            ax=ax,
            property="heat_conductivity",
            **{normal: float(temperature.coords[normal])},
        )
        x_coord_values = temperature.coords[x_coord_label]
        y_coord_values = temperature.coords[y_coord_label]
        ax.set_xlim(float(x_coord_values.min()), float(x_coord_values.max()))
        ax.set_ylim(float(y_coord_values.min()), float(y_coord_values.max()))
        ax.set_aspect("equal")
        return ax
