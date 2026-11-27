"""Defines charge boundary conditions."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from tidy3d.components.spice.sources.types import CurrentSourceType, VoltageSourceType
from tidy3d.components.tcad.boundary.abstract import HeatChargeBC
from tidy3d.components.tcad.generation_recombination import SurfaceRecombinationModelType
from tidy3d.components.types import TYPE_TAG_STR
from tidy3d.constants import AMP, VOLT

ContactModelType = Literal["ohmic", "schottky_mott"]


class VoltageBC(HeatChargeBC):
    """
    Contact held at a prescribed voltage.

    Notes
    -----

        In a charge simulation the source may hold an array of voltages, which sweeps the
        contact. A solution is computed for each voltage. A conduction simulation takes one
        voltage per contact.

        The default ``model="ohmic"`` holds the semiconductor at the contact in charge-neutral
        equilibrium, with both quasi-Fermi potentials at the applied voltage.

        ``model="schottky_mott"`` makes a Schottky contact. The electron barrier follows the
        Schottky-Mott rule [1]_ [2]_, :math:`\\phi_{Bn} = W - \\chi`, from the ``work_function``
        :math:`W` of the metal and the ``electron_affinity`` :math:`\\chi` of the semiconductor.
        The hole barrier is :math:`\\phi_{Bp} = E_g - \\phi_{Bn}`. Carriers cross the contact by
        thermionic emission [3]_. The electron flux into the metal is
        :math:`v_n (n - n_0)`, with :math:`n_0 = N_c \\exp(-\\phi_{Bn} / k_B T)` and
        :math:`v_n = A_n^* T^2 / (q N_c)`, and the hole flux is :math:`v_p (p - p_0)`, with
        :math:`p_0 = N_v \\exp(-\\phi_{Bp} / k_B T)` and :math:`v_p = A_p^* T^2 / (q N_v)`.
        With Fermi-Dirac statistics :math:`n_0` and :math:`p_0` use the Fermi-Dirac integral of
        order 1/2. Band-gap narrowing at the contact lowers each barrier by half the narrowing.

        A Schottky contact requires ``work_function`` on the metal its placement names, and
        ``electron_affinity``, ``richardson_electron`` and ``richardson_hole`` on the
        semiconductor it touches. :math:`\\phi_{Bn}` must be positive and smaller than
        :math:`E_g` at the lattice temperature of the contact. The contact must touch exactly one :class:`.SemiconductorMedium`. Its
        placement must name the metal, for example with the metal structure's
        :class:`.StructureBoundary`, and a :class:`.SimulationBoundary` or
        :class:`.StructureSimulationBoundary` placement is rejected. A Schottky contact cannot
        share its placement with a :class:`.SurfaceRecombinationBC`. It works with voltage
        sweeps, small-signal analyses and Fermi-Dirac statistics.

        A contact whose faces all lie on insulators is a gate. A gate requires ``work_function``
        on its metal and ``electron_affinity`` on every :class:`.SemiconductorMedium` of the
        simulation. Potentials are reported relative to the electron affinity
        :math:`\\chi_\\mathrm{ref}` of a reference semiconductor, so the gate face sits at
        :math:`V - (W - \\chi_\\mathrm{ref})`. The reference semiconductor is the background
        ``medium`` if it is a :class:`.SemiconductorMedium`. Otherwise it is the semiconductor
        structure with the lowest priority, and among equal priorities the first one in
        ``structures``.

        All ``VoltageBC`` entries on one :class:`.ChargeConductorMedium` structure must share
        one source. On the accelerated solver they form one terminal, whose sweep, small-signal
        drive and reported current cover all of its faces. Contact faces that touch must
        prescribe the same potential at their shared points and compatible small-signal
        drives.

        The legacy solver, selected with ``use_accelerated_solver=False``, supports only ohmic
        contacts whose faces all lie on semiconductors. It rejects Schottky contacts, any
        ``VoltageBC`` with a face on an insulator, and a swept or small-signal terminal named
        by several ``boundary_spec`` entries.

    Example
    -------
    >>> import tidy3d as td
    >>> voltage_source = td.DCVoltageSource(voltage=1)
    >>> voltage_bc = td.VoltageBC(source=voltage_source)

    References
    ----------
        .. [1] W. Schottky, "Halbleitertheorie der Sperrschicht," Naturwissenschaften 26(52),
               843 (1938). DOI: 10.1007/BF01774216.
        .. [2] N. F. Mott, "Note on the contact between a metal and an insulator or
               semi-conductor," Math. Proc. Cambridge Philos. Soc. 34(4), 568-572 (1938).
               DOI: 10.1017/S0305004100020570.
        .. [3] C. R. Crowell and S. M. Sze, "Current transport in metal-semiconductor
               barriers," Solid-State Electron. 9(11-12), 1035-1048 (1966).
               DOI: 10.1016/0038-1101(66)90127-4.
    """

    source: VoltageSourceType = Field(
        discriminator=TYPE_TAG_STR,
        title="Voltage",
        description="Voltage applied to the contact: a :class:`.DCVoltageSource`, "
        ":class:`.SSACVoltageSource` or :class:`.GroundVoltage`.",
        json_schema_extra={"units": VOLT},
    )

    model: ContactModelType = Field(
        default="ohmic",
        title="Contact model",
        description='Contact model, ``"ohmic"`` (default) or ``"schottky_mott"``. A Schottky '
        "contact requires ``work_function`` on the :class:`.ChargeConductorMedium` its placement "
        "names, and ``electron_affinity``, ``richardson_electron`` and ``richardson_hole`` on "
        "the :class:`.SemiconductorMedium` it touches. Schottky contacts are supported only by "
        "the accelerated solver.",
    )


class CurrentBC(HeatChargeBC):
    """Contact driven by a prescribed terminal current, whose potential is solved for.

    Notes
    -----

        The current is positive into the device. In 2D it is per micron of device depth. With
        ``symmetry``, it is the current of the whole device, not of the simulated part.

        All faces of one :class:`.ChargeConductorMedium` structure form one terminal. Several
        terminals may be current-driven, but at least one :class:`.VoltageBC` must fix the
        potential, and terminals joined through semiconductor regions must include a
        voltage-driven one. A nonzero current needs a path through semiconductor, not blocked
        by an :class:`.InsulatingBC`, to another contact. A terminal with zero current that is
        the only contact on its semiconductor regions floats, and its potential depends on
        where the solution starts. A floating terminal must be the only current-driven
        terminal, and it is rejected in a small-signal analysis. A contact that reaches only
        insulators is a gate and must be driven by a :class:`.VoltageBC`.

        The contact is ohmic by default. ``model="schottky_mott"`` makes it a Schottky contact,
        with the same model and requirements as on :class:`.VoltageBC`. A
        :class:`.SurfaceRecombinationBC` may share the placement of an ohmic contact. A
        Schottky contact, or a contact that shares its placement with a
        :class:`.SurfaceRecombinationBC`, cannot reach a heterojunction interface.

        An array of currents sweeps the terminal. The sweep solves zero current first, then
        the positive currents in increasing order, each from the previous solution. It then
        starts again from the zero-current solution and solves the negative currents by
        increasing magnitude. Only one terminal may sweep, by a voltage or a current array.
        The current-voltage data of a current sweep are indexed by the solved potential of the
        swept terminal, which need not increase with the current. Without any sweep, the
        current-voltage data hold one point, the current and solved potential of the first
        current-driven terminal in ``boundary_spec``.

        In a small-signal analysis a current-driven terminal is an open circuit. Its potential
        follows the small-signal drive and its current stays at the prescribed value. With a
        current sweep, the small-signal analysis runs at the last entry of ``current``, and
        ``at_voltages`` is not supported.

        Where the current-voltage curve passes through the requested current at more than one
        voltage, as in a region of negative differential resistance, the solution depends on
        where it starts. Closely spaced currents in a sweep follow one branch of the curve.

        ``CurrentBC`` is supported only in charge simulations on the accelerated solver.

    Example
    -------
    >>> import tidy3d as td
    >>> current_source = td.DCCurrentSource(current=1e-3)
    >>> current_bc = td.CurrentBC(source=current_source)
    """

    source: CurrentSourceType = Field(
        title="Current Source",
        description="Total current through this terminal, a :class:`.DCCurrentSource`. It is "
        "positive into the device and, in 2D, per micron of device depth. With ``symmetry``, it "
        "is the current of the whole device, not of the simulated part.",
        json_schema_extra={"units": AMP},
    )

    model: ContactModelType = Field(
        default="ohmic",
        title="Contact model",
        description='Contact model, ``"ohmic"`` (default) or ``"schottky_mott"``. A Schottky '
        "contact requires ``work_function`` on the :class:`.ChargeConductorMedium` its placement "
        "names, and ``electron_affinity``, ``richardson_electron`` and ``richardson_hole`` on "
        "the :class:`.SemiconductorMedium` it touches.",
    )


class InsulatingBC(HeatChargeBC):
    """Insulation boundary condition.

    Notes
    -----

        Sets zero normal electric field and zero normal current,
        :math:`\\nabla \\psi \\cdot \\mathbf{n} = 0` and :math:`\\mathbf{J} \\cdot \\mathbf{n} = 0`,
        with :math:`\\mathbf{n}` the normal to the boundary. On a :class:`.ChargeConductorMedium`
        that touches a semiconductor, it keeps the metal from forming a contact.

        On a face that also carries a :class:`.VoltageBC` or :class:`.CurrentBC`, the contact
        takes precedence whatever the order in ``boundary_spec``. If the placement of this
        condition names the contact's metal structure or medium, the later entry takes
        precedence instead.

    Example
    -------
    >>> bc = InsulatingBC()
    """


class SurfaceRecombinationBC(HeatChargeBC):
    """Surface recombination at a semiconductor surface or interface.

    Notes
    -----

        Adds a recombination flux to the carrier continuity equations at the boundary,

        .. math::

           \\mathbf{J}_n \\cdot \\hat{\\mathbf{n}} = -q\\,R_s(n,p),
           \\qquad
           \\mathbf{J}_p \\cdot \\hat{\\mathbf{n}} = +q\\,R_s(n,p),

        with :math:`\\hat{\\mathbf{n}}` the outward normal of the semiconductor and the rate
        :math:`R_s` [cm^-2 s^-1] given by ``model``. The interface traps carry no charge. Only
        ``Q_f`` adds a sheet charge to the Poisson equation.

        The condition may be placed on a free semiconductor surface, on an interface between a
        semiconductor and an insulator, or on a junction between two regions of the same
        semiconductor material, such as a regrowth or wafer-bonded interface. An interface with
        no :class:`SemiconductorMedium` on either side is rejected. These placements take
        :class:`SurfaceShockleyReedHallRecombination`. A heterojunction, where the two
        semiconductors differ in ``N_c``, ``N_v``, ``E_g`` or ``electron_affinity``, takes
        :class:`HeterojunctionSurfaceShockleyReedHallRecombination` instead, placed with a
        :class:`StructureStructureInterface` or a :class:`MediumMediumInterface` that names its
        two sides.

        The condition may also share the placement of an ohmic :class:`VoltageBC` or
        :class:`CurrentBC`. The majority carrier then keeps its equilibrium value at the contact,
        and the minority carrier flows into the metal at the rate :math:`S (c - c_0)`, with
        :math:`c` its density, :math:`c_0` its equilibrium density and :math:`S` its velocity,
        ``S_n`` for electrons and ``S_p`` for holes. On a contact, the model must be a
        :class:`SurfaceShockleyReedHallRecombination` without ``field_enhancement``, and ``Q_f``
        must be zero. The condition cannot share a placement with a Schottky contact, an
        :class:`InsulatingBC` or another ``SurfaceRecombinationBC``.

        ``SurfaceRecombinationBC`` is supported only by the accelerated solver.

    Example
    -------

        >>> import tidy3d as td
        >>> sr_bc = td.SurfaceRecombinationBC(
        ...     model=td.SurfaceShockleyReedHallRecombination(S_n=1e3, S_p=1e3),
        ... )
    """

    model: SurfaceRecombinationModelType = Field(
        ...,
        title="Surface recombination model",
        description="Surface recombination model: a :class:`.SurfaceShockleyReedHallRecombination` "
        "or a :class:`.HeterojunctionSurfaceShockleyReedHallRecombination`.",
        discriminator=TYPE_TAG_STR,
    )

    Q_f: float = Field(
        default=0.0,
        title="Fixed interface sheet charge density",
        description="Signed fixed sheet charge density at the interface, added to the Poisson "
        "equation. A negative charge, such as that of Al2O3 on Si, attracts holes and repels "
        "electrons. It must be zero on a placement shared with a :class:`.VoltageBC` or "
        ":class:`.CurrentBC`.",
        json_schema_extra={"units": "C/cm^2"},
    )
