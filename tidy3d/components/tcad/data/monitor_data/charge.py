"""Monitor level data, store the DataArrays associated with a single heat-charge monitor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import Field, model_validator

from tidy3d.components.data.data_array import (
    AbstractSpatialDataArray,
    IndexedFieldVoltageDataArray,
    IndexedVoltageDataArray,
    PointDataArray,
    SpatialDataArray,
    SpatialVoltageDataArray,
    SteadyVoltageDataArray,
)
from tidy3d.components.data.utils import TetrahedralGridDataset, TriangularGridDataset
from tidy3d.components.tcad.data.monitor_data.abstract import (
    VOLTAGE_MATCH_TOL,
    HeatChargeMonitorData,
)
from tidy3d.components.tcad.monitors.charge import (
    SelfHeatingMonitor,
    SteadyCapacitanceMonitor,
    SteadyChargeResidualMonitor,
    SteadyCurrentDensityMonitor,
    SteadyDopingMonitor,
    SteadyElectricFieldMonitor,
    SteadyEnergyBandMonitor,
    SteadyFreeCarrierMonitor,
    SteadyGenerationRecombinationMonitor,
    SteadyPotentialMonitor,
)
from tidy3d.components.types import TYPE_TAG_STR
from tidy3d.components.types.base import discriminated_union
from tidy3d.components.viz import add_ax_if_none
from tidy3d.constants import VOLUMETRIC_HEAT_RATE
from tidy3d.exceptions import DataError

if TYPE_CHECKING:
    from tidy3d.compat import Self
    from tidy3d.components.types import Ax

FieldDataset = (
    discriminated_union(TriangularGridDataset | TetrahedralGridDataset)
    | SpatialDataArray
    | SpatialVoltageDataArray
)

UnstructuredFieldType = discriminated_union(TriangularGridDataset | TetrahedralGridDataset)

# A 1D (line) monitor has no unstructured form, so its field is Cartesian; in a charge
# simulation it is also resolved over bias.
VoltageFieldDataset = UnstructuredFieldType | SpatialVoltageDataArray

# Bias-independent field: the doping does not change with the applied voltage.
DopingFieldDataset = UnstructuredFieldType | SpatialDataArray


class SteadyPotentialData(HeatChargeMonitorData):
    """Stores the electric potential :math:`\\psi` from a Charge or Conduction simulation.

    Notes
    -----
    The reference of the potential is described in :class:`.SteadyPotentialMonitor`.
    """

    monitor: SteadyPotentialMonitor = Field(
        title="Electric potential monitor",
        description="Electric potential monitor associated with the data.",
    )

    potential: FieldDataset | None = Field(
        default=None,
        title="Electric potential series",
        description="Electric potential at each bias point.",
        json_schema_extra={"units": "V"},
    )

    @property
    def field_components(self) -> dict[str, FieldDataset | None]:
        """Maps the field components to their associated data."""
        return {"potential": self.potential}


class SteadyFreeCarrierData(HeatChargeMonitorData):
    """
    Stores the electron and hole concentrations :math:`n` and :math:`p` in :math:`cm^{-3}`
    from a Charge simulation, at each bias point.
    """

    monitor: SteadyFreeCarrierMonitor = Field(
        title="Free carrier monitor",
        description="Free carrier monitor associated with the data.",
    )

    electrons: VoltageFieldDataset | None = Field(
        default=None,
        title="Electrons series",
        description=r"Electron concentration :math:`n` at each bias point.",
        json_schema_extra={"units": "1/cm^3"},
    )
    # n = electrons

    holes: VoltageFieldDataset | None = Field(
        default=None,
        title="Holes series",
        description=r"Hole concentration :math:`p` at each bias point.",
        json_schema_extra={"units": "1/cm^3"},
    )
    # p = holes

    @property
    def field_components(self) -> dict[str, VoltageFieldDataset | None]:
        """Maps the field components to their associated data."""
        return {"electrons": self.electrons, "holes": self.holes}

    @model_validator(mode="after")
    def check_correct_data_type(self) -> Self:
        """Issue error if incorrect data type is used"""
        field_data = {field: getattr(self, field) for field in ["electrons", "holes"]}
        for field, data in field_data.items():
            if isinstance(data, TetrahedralGridDataset) or isinstance(data, TriangularGridDataset):
                if not isinstance(data.values, IndexedVoltageDataArray):
                    raise ValueError(
                        f"In the data associated with monitor {self.monitor}, the "
                        f"field {field} does not contain data associated to any voltage value."
                    )
        return self


class SteadyDopingData(HeatChargeMonitorData):
    """
    Stores the doping and the ionized dopant concentrations of a charge simulation.

    Notes
    -----

        ``donors`` and ``acceptors`` are the total donor and acceptor concentrations :math:`N_d`
        and :math:`N_a` in :math:`cm^{-3}`. They do not depend on bias and carry no voltage
        coordinate.

        ``ionized_donors`` and ``ionized_acceptors`` are the concentrations :math:`N_d^+` and
        :math:`N_a^-` that enter the Poisson equation, at each bias point. They are ``None``
        unless a semiconductor medium of the simulation sets ``donor_ionization`` or
        ``acceptor_ionization``.
    """

    monitor: SteadyDopingMonitor = Field(
        title="Doping monitor",
        description="Doping monitor associated with the data.",
    )

    donors: DopingFieldDataset | None = Field(
        default=None,
        title="Donors",
        description=r"Total donor concentration :math:`N_d`, independent of bias.",
        json_schema_extra={"units": "1/cm^3"},
    )

    acceptors: DopingFieldDataset | None = Field(
        default=None,
        title="Acceptors",
        description=r"Total acceptor concentration :math:`N_a`, independent of bias.",
        json_schema_extra={"units": "1/cm^3"},
    )

    ionized_donors: VoltageFieldDataset | None = Field(
        default=None,
        title="Ionized donors series",
        description=r"Ionized donor concentration :math:`N_d^+` at each bias point. "
        "``None`` unless a semiconductor medium sets ``donor_ionization`` or "
        "``acceptor_ionization``.",
        json_schema_extra={"units": "1/cm^3"},
    )

    ionized_acceptors: VoltageFieldDataset | None = Field(
        default=None,
        title="Ionized acceptors series",
        description=r"Ionized acceptor concentration :math:`N_a^-` at each bias point. "
        "``None`` unless a semiconductor medium sets ``donor_ionization`` or "
        "``acceptor_ionization``.",
        json_schema_extra={"units": "1/cm^3"},
    )

    @property
    def field_components(self) -> dict[str, DopingFieldDataset | VoltageFieldDataset | None]:
        """Maps the field components to their associated data."""
        return {
            "donors": self.donors,
            "acceptors": self.acceptors,
            "ionized_donors": self.ionized_donors,
            "ionized_acceptors": self.ionized_acceptors,
        }

    @model_validator(mode="after")
    def check_correct_data_type(self) -> Self:
        """Issue error if the voltage coordinate is missing from ionized fields or present in the doping."""
        for field, data in self.field_components.items():
            if not isinstance(data, TetrahedralGridDataset | TriangularGridDataset):
                continue
            has_voltage = isinstance(data.values, IndexedVoltageDataArray)
            if field.startswith("ionized") and not has_voltage:
                raise ValueError(
                    f"In the data associated with monitor {self.monitor}, the "
                    f"field {field} does not contain data associated to any voltage value."
                )
            if not field.startswith("ionized") and has_voltage:
                raise ValueError(
                    f"In the data associated with monitor {self.monitor}, the "
                    f"field {field} does not depend on bias and must not contain a voltage coordinate."
                )
        return self


class SteadyEnergyBandData(HeatChargeMonitorData):
    """
    Stores the energy bands from a Charge simulation, in eV, at each bias point.

    Notes
    -----

    The fields are:

     .. list-table::
       :widths: 25 25 75
       :header-rows: 1

       * - Symbol
         - Parameter Name
         - Description
       * - :math:`E_c`
         - ``Ec``
         - Energy of the bottom of the conduction band
       * - :math:`E_v`
         - ``Ev``
         - Energy of the top of the valence band
       * - :math:`E_i`
         - ``Ei``
         - Intrinsic Fermi level
       * - :math:`E_{fn}`
         - ``Efn``
         - Quasi-Fermi level for electrons
       * - :math:`E_{fp}`
         - ``Efp``
         - Quasi-Fermi level for holes

    The energies share the reference of the electric potential :math:`\\psi`:

    .. math::

        E_c = -q\\psi - (\\chi - \\chi_\\mathrm{ref}) - \\frac{\\Delta E_g}{2}, \\qquad
        E_v = E_c - E_g + \\Delta E_g

    where :math:`\\chi` is the electron affinity of the local semiconductor,
    :math:`\\chi_\\mathrm{ref}` that of the reference semiconductor described in
    :class:`.VoltageBC`, and :math:`\\Delta E_g` the band-gap narrowing. The legacy solver
    ignores the electron affinity. :math:`E_{fn}` and :math:`E_{fp}` follow from :math:`n`
    and :math:`p` with the carrier statistics of the analysis. Outside semiconductors the
    fields are 0.
    """

    monitor: SteadyEnergyBandMonitor = Field(
        title="Energy band monitor",
        description="Energy band monitor associated with the data.",
    )

    Ec: VoltageFieldDataset | None = Field(
        default=None,
        title="Conduction band series",
        description="Energy of the bottom of the conduction band :math:`E_c` at each bias point.",
        json_schema_extra={"units": "eV"},
    )

    Ev: VoltageFieldDataset | None = Field(
        default=None,
        title="Valence band series",
        description="Energy of the top of the valence band :math:`E_v` at each bias point.",
        json_schema_extra={"units": "eV"},
    )

    Ei: VoltageFieldDataset | None = Field(
        default=None,
        title="Intrinsic Fermi level series",
        description="Intrinsic Fermi level :math:`E_i` at each bias point.",
        json_schema_extra={"units": "eV"},
    )

    Efn: VoltageFieldDataset | None = Field(
        default=None,
        title="Electron's quasi-Fermi level series",
        description="Electron quasi-Fermi level :math:`E_{fn}` at each bias point.",
        json_schema_extra={"units": "eV"},
    )

    Efp: VoltageFieldDataset | None = Field(
        default=None,
        title="Hole's quasi-Fermi level series",
        description="Hole quasi-Fermi level :math:`E_{fp}` at each bias point.",
        json_schema_extra={"units": "eV"},
    )

    @property
    def field_components(self) -> dict[str, VoltageFieldDataset | None]:
        """Maps the field components to their associated data."""
        return {"Ec": self.Ec, "Ev": self.Ev, "Ei": self.Ei, "Efn": self.Efn, "Efp": self.Efp}

    @model_validator(mode="after")
    def check_correct_data_type(self) -> Self:
        """Issue error if incorrect data type is used"""

        field_data = {field: getattr(self, field) for field in ["Ec", "Ev", "Ei", "Efn", "Efp"]}

        for field, data in field_data.items():
            if isinstance(data, TetrahedralGridDataset) or isinstance(data, TriangularGridDataset):
                if not isinstance(data.values, IndexedVoltageDataArray):
                    raise ValueError(
                        f"In the data associated with monitor {self.monitor}, the "
                        f"field {field} does not contain data associated to any voltage value."
                    )

        return self

    @add_ax_if_none
    def plot(self, ax: Ax = None, **sel_kwargs: Any) -> Ax:
        """Plot the 1D cross-section of the energy bandgap diagram.

        Parameters
        ----------
        ax : matplotlib.axes._subplots.Axes = None
            matplotlib axes to plot on, if not specified, one is created.
        sel_kwargs : keyword arguments used to perform ``.sel()`` selection in the monitor data.
            These kwargs can select over the spatial dimensions (``x``, ``y``, or ``z``)
            and the bias voltage (``voltage``).
            For the plotting to work appropriately, the resulting data after selection must contain
            only one coordinate with len > 1.
            Furthermore, these should be spatial coordinates (``x``, ``y``, or ``z``).
        Returns
        -------
        matplotlib.axes._subplots.Axes
            The supplied or created matplotlib axes.
        """

        selection_data = {}

        # a 1D monitor records a Cartesian field, which carries 'voltage' directly rather
        # than on its 'values'
        is_cartesian = isinstance(self.Ec, AbstractSpatialDataArray)
        voltages = self.Ec.coords["voltage"] if is_cartesian else self.Ec.values.coords["voltage"]
        if ("voltage" not in sel_kwargs) and (voltages.size > 1):
            raise DataError(
                "'voltage' is not selected for the plot with multiple voltage data points."
            )

        # the selection below snaps to the nearest recorded bias, which would quietly plot a
        # different operating point than the one asked for
        if "voltage" in sel_kwargs:
            recorded = np.atleast_1d(voltages.data)
            if not np.any(
                np.isclose(recorded, sel_kwargs["voltage"], rtol=0.0, atol=VOLTAGE_MATCH_TOL)
            ):
                raise DataError(
                    f"No recorded bias matches voltage={sel_kwargs['voltage']} for monitor "
                    f"'{self.monitor.name}'; available: {recorded.tolist()}."
                )

        selection_data = {coord: sel_kwargs[coord] for coord in "xyz" if coord in sel_kwargs.keys()}
        N_coords = len(selection_data.keys())

        if "voltage" in sel_kwargs:
            selection_data["voltage"] = sel_kwargs["voltage"]

        if isinstance(self.Ec, TetrahedralGridDataset):
            if N_coords != 2:
                raise DataError(
                    "2 spatial coordinate values have to be defined to plot the 1D cross-section figure for a 3D dataset."
                )

        elif isinstance(self.Ec, TriangularGridDataset):
            if N_coords != 1:
                raise DataError(
                    "1 spatial coordinate value has to be defined to plot the 1D cross-section figure for a 2D dataset."
                )

            for index, coord_name in enumerate(["x", "y", "z"]):
                if coord_name in selection_data:
                    axis = index
                    continue

            if axis == self.Ec.normal_axis:
                raise DataError(
                    f"Triangular grid (normal: {self.Ec.normal_axis}) cannot be sliced by a parallel plane."
                )

        elif N_coords != 0:
            raise DataError(
                "No spatial coordinate value has to be defined to plot the 1D cross-section "
                "figure for a 1D dataset."
            )

        band_data = {
            "Ec": self.Ec,
            "Ev": self.Ev,
            "Ei": self.Ei,
            "Efn": self.Efn,
            "Efp": self.Efp,
        }

        for coord_name, coord_val in selection_data.items():
            band_data = {
                name: data.sel(**{coord_name: coord_val}, method="nearest")
                for name, data in band_data.items()
            }

        if is_cartesian:
            # the monitor's two zero-size dimensions survive as singletons
            band_data = {name: data.squeeze(drop=True) for name, data in band_data.items()}
            if all(data.ndim == 0 for data in band_data.values()):
                raise DataError(
                    f"The data for monitor '{self.monitor.name}' is a single point, which has "
                    "no spatial extent to plot the energy bands against."
                )

        for name, data in band_data.items():
            data.plot(ax=ax, label=name)
        ax.legend()

        return ax


class SteadyCapacitanceData(HeatChargeMonitorData):
    """
    Stores the capacitance data of a :class:`.SteadyCapacitanceMonitor`.

    Notes
    -----

    The electron and hole capacitances :math:`C_n` and :math:`C_p` are the derivatives, with
    respect to the swept voltage, of the electron charge :math:`Q_n = q \\int n \\, dV` and
    the hole charge :math:`Q_p = q \\int p \\, dV` integrated over the monitor region. Where
    a medium sets ``donor_ionization`` or ``acceptor_ionization``, the charges also count the
    carriers bound on dopants, :math:`Q_n = q \\int (n + N_d - N_d^+) \\, dV` and
    :math:`Q_p = q \\int (p + N_a - N_a^-) \\, dV`. At a bias point :math:`V_i` of the sweep
    the derivative is the central difference over the neighboring bias points:

    .. math::

        C_{n,p}(V_i) = \\frac{Q_{n,p}(V_{i+1}) - Q_{n,p}(V_{i-1})}{V_{i+1} - V_{i-1}}

    The first and the last bias point use the difference to their single neighbor. The bias
    points need not be equally spaced. The capacitance is NaN at a bias point whose two
    difference neighbors lie less than 1e-7 V apart, for example at the last bias point when
    the last two lie less than 1e-7 V apart. The capacitances are in fF in 3D and in fF/μm in
    2D.
    """

    monitor: SteadyCapacitanceMonitor = Field(
        title="Capacitance monitor",
        description="Capacitance monitor associated with the data.",
    )

    hole_capacitance: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Hole capacitance",
        description="Hole capacitance :math:`C_p = dQ_p/dV` of the monitor region. "
        "Units: fF (3D) or fF/μm (2D, per unit length).",
        json_schema_extra={"units": "fF"},
    )
    # C_p = hole_capacitance

    electron_capacitance: SteadyVoltageDataArray | None = Field(
        default=None,
        title="Electron capacitance",
        description="Electron capacitance :math:`C_n = dQ_n/dV` of the monitor region. "
        "Units: fF (3D) or fF/μm (2D, per unit length).",
        json_schema_extra={"units": "fF"},
    )
    # C_n = electron_capacitance

    @property
    def field_components(self) -> dict[str, UnstructuredFieldType]:
        """Maps the field components to their associated data."""
        return {}

    @property
    def symmetry_expanded_copy(self) -> SteadyCapacitanceData:
        """Return copy of self with symmetry applied."""
        num_symmetries = np.sum(np.array([1 if d > 0 else 0 for d in self.symmetry]))
        scaling_factor = np.power(2, num_symmetries)

        if self.hole_capacitance is None:
            new_hole_capacitance = None
        else:
            new_values = self.hole_capacitance.values * scaling_factor
            new_hole_capacitance = SteadyVoltageDataArray(
                data=new_values, coords=self.hole_capacitance.coords
            )

        if self.electron_capacitance is None:
            new_electron_capacitance = None
        else:
            new_values = self.electron_capacitance.values * scaling_factor
            new_electron_capacitance = SteadyVoltageDataArray(
                data=new_values, coords=self.electron_capacitance.coords
            )

        return self.updated_copy(
            hole_capacitance=new_hole_capacitance,
            electron_capacitance=new_electron_capacitance,
            symmetry=(0, 0, 0),
            deep=False,
            validate=False,
        )


class SteadyElectricFieldData(HeatChargeMonitorData):
    """
    Stores the electric field :math:`\\vec{E} = -\\nabla \\psi` in :math:`V/\\mu m` from a
    Charge or Conduction simulation.
    """

    monitor: SteadyElectricFieldMonitor = Field(
        title="Electric field monitor",
        description="Electric field monitor associated with the data.",
    )

    E: UnstructuredFieldType | None = Field(
        default=None,
        title="Electric field",
        description="Electric field vector at each bias point.",
        json_schema_extra={"units": ":math:`V/\\mu m`"},
    )

    @property
    def field_components(self) -> dict[str, UnstructuredFieldType]:
        """Maps the field components to their associated data."""
        return {"E": self.E}

    @model_validator(mode="after")
    def check_correct_data_type(self) -> Self:
        """Issue error if incorrect data type is used"""

        if isinstance(self.E, TetrahedralGridDataset) or isinstance(self.E, TriangularGridDataset):
            if not isinstance(self.E.values, (IndexedFieldVoltageDataArray, PointDataArray)):
                raise ValueError(
                    f"The data associated with monitor {self.monitor.name} must contain a field. This can be "
                    "defined with 'IndexedFieldVoltageDataArray' or 'PointDataArray'."
                )

        return self


class SteadyChargeResidualData(HeatChargeMonitorData):
    """Stores the residuals recorded by a :class:`.SteadyChargeResidualMonitor`.

    Notes
    -----
        Each field is the signed residual of one equation at each bias point. The Poisson and
        continuity residuals are dimensionless and on the scale that
        ``ChargeToleranceSpec.rel_tol`` bounds, so the points with the largest magnitude show
        where the solution is least converged.

        The heat equation residual is not normalized. It is the imbalance of the discrete heat
        equation at each mesh node, and the heat solve stops on a fixed internal tolerance
        rather than on ``rel_tol``. Compare its values with each other, to see where the
        temperature is least converged, not with the other three residuals.
    """

    monitor: SteadyChargeResidualMonitor = Field(
        title="Residual monitor",
        description="Residual monitor associated with the data.",
    )

    residual_potential: VoltageFieldDataset = Field(
        title="Potential residual",
        description="Signed residual of the Poisson equation :math:`R_\\psi`.",
        json_schema_extra={"units": "dimensionless"},
    )

    residual_electrons: VoltageFieldDataset = Field(
        title="Electron continuity residual",
        description="Signed residual of the electron continuity equation :math:`R_n`.",
        json_schema_extra={"units": "dimensionless"},
    )

    residual_holes: VoltageFieldDataset = Field(
        title="Hole continuity residual",
        description="Signed residual of the hole continuity equation :math:`R_p`.",
        json_schema_extra={"units": "dimensionless"},
    )

    residual_temperature: VoltageFieldDataset | None = Field(
        default=None,
        title="Thermal residual",
        description="Signed residual of the heat equation :math:`R_T`. ``None`` unless the "
        "analysis solves the lattice temperature.",
        json_schema_extra={"units": "dimensionless"},
    )

    @property
    def field_components(self) -> dict[str, VoltageFieldDataset | None]:
        """Maps the field components to their associated data."""
        components: dict[str, VoltageFieldDataset | None] = {
            "residual_potential": self.residual_potential,
            "residual_electrons": self.residual_electrons,
            "residual_holes": self.residual_holes,
        }
        if self.residual_temperature is not None:
            components["residual_temperature"] = self.residual_temperature
        return components


class SelfHeatingData(HeatChargeMonitorData):
    """
    Stores the volumetric self-heating rate :math:`q` from a Charge or Conduction simulation.

    Notes
    -----
        ``heat_rate`` is the volumetric heat generation rate in :math:`W/\\mu m^3`: the Joule
        heating :math:`\\vec{J} \\cdot \\vec{E}` in a Conduction simulation, and the sum of
        Joule and recombination heating in a Charge simulation. Positive values generate
        heat, as in :class:`.HeatSource`, so the field resampled with
        ``to_spatial_data_array`` can be the ``rate`` of a :class:`.HeatSource`.
    """

    monitor: SelfHeatingMonitor = Field(
        title="Self-heating monitor",
        description="Self-heating monitor associated with the data.",
    )

    heat_rate: FieldDataset | None = Field(
        default=None,
        title="Volumetric heat rate",
        description="Volumetric heat generation rate at each bias point.",
        json_schema_extra={"units": VOLUMETRIC_HEAT_RATE},
    )

    @property
    def field_components(self) -> dict[str, FieldDataset | None]:
        """Maps the field components to their associated data."""
        return {"heat_rate": self.heat_rate}

    def total_power(self, voltage: float | None = None) -> float:
        """Integrate the heat rate over the recorded region.

        Returns watts in 3D and watts per micrometer of depth in 2D. Compare it with the
        integral of the field resampled by ``to_spatial_data_array`` to see how much power
        the resampling loses.

        Parameters
        ----------
        voltage : float = None
            Bias point to integrate. Required when the data holds more than one bias.

        Returns
        -------
        float
            The integrated heat generation rate.
        """
        data = self._resolve_field(field="heat_rate")
        if isinstance(data, AbstractSpatialDataArray):
            raise DataError(
                f"The data for monitor '{self.monitor.name}' is already Cartesian; integrate "
                "it directly with xarray rather than through 'total_power'."
            )

        data = self._select_voltage(data=data, voltage=voltage)
        cell_values = np.asarray(data.get_cell_values(), dtype=float)
        cell_volumes = np.asarray(data.get_cell_volumes(), dtype=float)
        return float((cell_values * cell_volumes).sum())


class SteadyCurrentDensityData(HeatChargeMonitorData):
    """
    Stores the current density :math:`\\vec{J}` in :math:`A/\\mu m^2` from a Charge or
    Conduction simulation, in 2D and in 3D simulations alike.
    """

    monitor: SteadyCurrentDensityMonitor = Field(
        title="Current density monitor",
        description="Current density monitor associated with the data.",
    )

    J: UnstructuredFieldType | None = Field(
        default=None,
        title="Current density",
        description="Current density vector at each bias point.",
        discriminator=TYPE_TAG_STR,
        json_schema_extra={"units": ":math:`A/\\mu m^2`"},
    )

    @property
    def field_components(self) -> dict[str, UnstructuredFieldType]:
        """Maps the field components to their associated data."""
        return {"J": self.J}

    @model_validator(mode="after")
    def check_correct_data_type(self) -> Self:
        """Issue error if incorrect data type is used"""

        mnt = self.monitor
        J = self.J

        if isinstance(J, TetrahedralGridDataset) or isinstance(J, TriangularGridDataset):
            AcceptedTypes = (IndexedFieldVoltageDataArray, PointDataArray)
            if not isinstance(J.values, AcceptedTypes):
                raise ValueError(
                    f"In the data associated with monitor {mnt}, must contain a field. This can be "
                    "defined with IndexedFieldVoltageDataArray or PointDataArray."
                )

        return self


class SteadyGenerationRecombinationData(HeatChargeMonitorData):
    """Stores the generation-recombination rates from a Charge simulation.

    Notes
    -----
        ``net_recombination`` is the net rate :math:`U = R - G` that enters the carrier
        continuity equations, summed over every generation and recombination mechanism active
        in the media of the simulation. Recombination is positive and generation is negative.
        The other fields hold the contribution of each mechanism on the same sign convention.
        Each is ``None`` unless a semiconductor medium of the simulation uses the mechanism,
        and together they sum to ``net_recombination``. ``shockley_reed_hall`` includes the
        field enhancement of a :class:`.HurkxTrapAssistedTunneling` model. Rates are in
        :math:`cm^{-3}\\,s^{-1}`, at each bias point.
    """

    monitor: SteadyGenerationRecombinationMonitor = Field(
        title="Generation-recombination monitor",
        description="Generation-recombination monitor associated with the data.",
    )

    net_recombination: VoltageFieldDataset | None = Field(
        default=None,
        title="Net generation-recombination rate",
        description="Net generation-recombination rate :math:`U = R - G` that enters the "
        "continuity equations, summed over every mechanism active in the media of the "
        "simulation. Recombination is positive and generation is negative.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    impact_ionization: VoltageFieldDataset | None = Field(
        default=None,
        title="Impact-ionization generation rate",
        description="Contribution of impact ionization, :math:`-G_\\mathrm{ii}`, which is "
        "negative. ``None`` unless a medium uses :class:`.SelberherrImpactIonization`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    shockley_reed_hall: VoltageFieldDataset | None = Field(
        default=None,
        title="Shockley-Read-Hall recombination rate",
        description="Contribution of Shockley-Read-Hall recombination, "
        ":math:`R_\\mathrm{SRH}`, positive where :math:`np > n_i^2` and "
        "negative where :math:`np < n_i^2`. ``None`` unless a medium uses "
        ":class:`.ShockleyReedHallRecombination`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    auger: VoltageFieldDataset | None = Field(
        default=None,
        title="Auger recombination rate",
        description="Contribution of Auger recombination, "
        ":math:`R_\\mathrm{Auger}`, positive where :math:`np > n_i^2` and "
        "negative where :math:`np < n_i^2`. ``None`` unless a medium uses "
        ":class:`.AugerRecombination`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    radiative: VoltageFieldDataset | None = Field(
        default=None,
        title="Radiative recombination rate",
        description="Contribution of radiative recombination, "
        ":math:`R_\\mathrm{rad}`, positive where :math:`np > n_i^2` and "
        "negative where :math:`np < n_i^2`. ``None`` unless a medium uses "
        ":class:`.RadiativeRecombination`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    band_to_band_tunneling: VoltageFieldDataset | None = Field(
        default=None,
        title="Band-to-band tunneling rate",
        description="Contribution of band-to-band tunneling, "
        ":math:`-G_\\mathrm{btbt}`, negative (net generation) where "
        ":math:`np < n_i^2`, as in a reverse-biased junction, and positive where "
        ":math:`np > n_i^2`. ``None`` unless a medium uses "
        ":class:`.HurkxDirectBandToBandTunneling`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    distributed_generation: VoltageFieldDataset | None = Field(
        default=None,
        title="Distributed carrier generation rate",
        description="Contribution of distributed carrier generation, "
        ":math:`-G_\\mathrm{dist}`, which is negative. ``None`` unless a medium uses "
        ":class:`.DistributedGeneration`.",
        json_schema_extra={"units": "1/(cm^3 s)"},
    )

    @property
    def field_components(self) -> dict[str, VoltageFieldDataset | None]:
        """Maps the field components to their associated data."""
        # ``net_recombination`` stays present even when ``None`` so missing data
        # is reported like other monitors; per-mechanism entries appear only
        # when populated.
        components: dict[str, VoltageFieldDataset | None] = {
            "net_recombination": self.net_recombination
        }
        optional = {
            "impact_ionization": self.impact_ionization,
            "shockley_reed_hall": self.shockley_reed_hall,
            "auger": self.auger,
            "radiative": self.radiative,
            "band_to_band_tunneling": self.band_to_band_tunneling,
            "distributed_generation": self.distributed_generation,
        }
        components.update({name: data for name, data in optional.items() if data is not None})
        return components

    @model_validator(mode="after")
    def check_correct_data_type(self) -> Self:
        """Issue error if incorrect data type is used"""
        fields = [
            "net_recombination",
            "impact_ionization",
            "shockley_reed_hall",
            "auger",
            "radiative",
            "band_to_band_tunneling",
            "distributed_generation",
        ]
        field_data = {field: getattr(self, field) for field in fields}
        for field, data in field_data.items():
            if isinstance(data, TetrahedralGridDataset) or isinstance(data, TriangularGridDataset):
                if not isinstance(data.values, IndexedVoltageDataArray):
                    raise ValueError(
                        f"In the data associated with monitor {self.monitor}, the "
                        f"field {field} does not contain data associated to any voltage value."
                    )
        return self
