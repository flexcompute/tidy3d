"""TFSF, fixed-angle, and dipole-emission source validation for ``Simulation``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import autograd.numpy as np
from flexcompute.em.material.medium.comparison import optical_medium_key

from tidy3d.components.base import cached_property
from tidy3d.components.geometry.base import Box
from tidy3d.components.scene import Scene
from tidy3d.components.source.field import TFSF, PlaneWave
from tidy3d.components.structure import Structure
from tidy3d.constants import C_0, inf
from tidy3d.exceptions import (
    SetupError,
)

if TYPE_CHECKING:
    from tidy3d.components.medium import AbstractMedium
    from tidy3d.components.source.utils import SourceType
    from tidy3d.components.types import ArrayFloat1D


@staticmethod
def _get_periodic_fixed_angle_sources(
    sources: tuple[SourceType, ...],
) -> tuple[SourceType, ...]:
    """Periodic fixed-angle :class:`PlaneWave` sources.

    ``TFSF`` sources with ``FixedAngleSpec`` are intentionally
    excluded — only a fixed-angle :class:`PlaneWave` is a periodic
    fixed-angle source, and the FDTD rule ``validate_fixed_angle_components``
    prohibits combining the two.
    """

    return [
        source
        for source in sources
        if isinstance(source, PlaneWave) and source._is_periodic_fixed_angle
    ]


def _dipole_emission_tfsf_source(self: Any) -> TFSF:
    """Return the single TFSF source associated with a dipole-emission monitor."""
    if len(self.sources) != 1 or not isinstance(self.sources[0], TFSF):
        raise SetupError(
            "DipoleEmissionMonitor postprocessing requires a simulation with exactly "
            "one source, and that source must be a TFSF source."
        )
    return self.sources[0]


@staticmethod
def _dipole_emission_tfsf_injection_plane(source: TFSF) -> Box:
    """Planar TFSF injection face used as the dipole-emission collection side."""
    injection_plane_size = list(source.size)
    injection_plane_size[source.injection_axis] = 0.0
    return Box(center=tuple(source.injection_plane_center), size=tuple(injection_plane_size))


def _dipole_emission_tfsf_injection_medium(
    self: Any,
    source: TFSF,
) -> AbstractMedium:
    """Return the single public optical medium intersecting the TFSF injection face."""
    injection_plane = self._dipole_emission_tfsf_injection_plane(source)
    simulation_background = Structure(
        geometry=Box(size=self.size, center=self.center),
        medium=self.medium,
    )
    plane_media = Scene.intersecting_media(
        injection_plane, [simulation_background, *list(self.structures or [])]
    )
    public_plane_media = {
        optical_medium_key(Structure._get_public_optical_medium(medium)) for medium in plane_media
    }
    if len(public_plane_media) != 1:
        raise SetupError(
            "DipoleEmissionMonitor requires a homogeneous medium on the TFSF injection "
            f"plane; found {len(public_plane_media)} public optical media."
        )
    public_medium = next(iter(public_plane_media))
    if public_medium is None:
        raise SetupError(
            "DipoleEmissionMonitor requires an optical medium on the TFSF injection plane."
        )
    return public_medium


def _dipole_emission_background_index(
    self: Any,
    source: TFSF,
    freqs: ArrayFloat1D,
) -> float:
    """Validate and return the real nondispersive index on the TFSF injection side."""
    medium = self._dipole_emission_tfsf_injection_medium(source)
    background_n = np.asarray(medium.background_index_from_freqs(freqs), dtype=complex)
    if not np.allclose(background_n.imag, 0.0):
        raise SetupError(
            "DipoleEmissionMonitor requires real TFSF injection-side refractive index."
        )
    if not np.allclose(background_n.real, background_n.real[0], rtol=1e-12, atol=0.0):
        raise SetupError(
            "DipoleEmissionMonitor requires nondispersive TFSF injection-side refractive index."
        )
    return float(background_n.real[0])


def _aux_tfsf_source(self: Any, source: TFSF) -> PlaneWave:
    """Create the auxiliary plane wave source for a give TFSF source."""
    # center and size of the plane wave source
    source_size = [inf] * 3
    source_size[source.injection_axis] = 0
    source_center = list(source.injection_plane_center)

    # since we need to access values of the aux self at dual grid locations below the actual
    # injection plane, we need to place the aux sim's source at least one full cell below the
    # location of the injection plane; for good measure, we'll offset the source by two cells
    src_grid = self.discretize(source, extend=False)
    src_grid_sizes = src_grid.sizes.to_list
    if source.direction == "+":
        offset = -sum(src_grid_sizes[source.injection_axis][0:2])
    else:
        offset = sum(src_grid_sizes[source.injection_axis][-1:-3:-1])
    source_center[source.injection_axis] += offset

    # Make sure that the new source center is within the simulation bounds
    sim_axis_bounds = [self.bounds[i][source.injection_axis] for i in range(2)]
    if (
        source_center[source.injection_axis] < sim_axis_bounds[0]
        or source_center[source.injection_axis] > sim_axis_bounds[1]
    ):
        raise SetupError(
            "The TFSF source is too close to the simulation domain boundary along the "
            "injection axis. Slightly increase the simulation domain size along that "
            "dimension, or decrease the source size."
        )

    # Pre-compensate the source-time so the unit-amplitude
    # reference lands at the injection plane (the box face), not
    # at the aux source plane that sits ``|offset|`` along the
    # propagation direction. For lossless source-side media this
    # is purely a phase shift; for lossy media it also pre-
    # amplifies by ``exp(+Im(kz)·|offset|)`` to undo the decay
    # over ``|offset|``. The medium at the injection plane is
    # queried stacking-aware (a structure overlapping the source
    # plane changes the local ``n``); fall back to ``self.medium``
    # if multiple public optical media are visible there.
    source_time = source.source_time
    injection_plane_size = list(source.size)
    injection_plane_size[source.injection_axis] = 0.0
    injection_plane_probe = Box(
        center=tuple(source.injection_plane_center),
        size=tuple(injection_plane_size),
    )
    injection_bg = Structure(geometry=Box(size=self.size, center=self.center), medium=self.medium)
    plane_mediums = Scene.intersecting_media(
        injection_plane_probe, [injection_bg, *list(self.structures or [])]
    )
    public_plane_media = {
        optical_medium_key(Structure._get_public_optical_medium(medium)) for medium in plane_mediums
    }
    injection_medium = (
        next(iter(public_plane_media))
        if len(public_plane_media) == 1
        else Structure._get_public_optical_medium(self.medium)
    )
    try:
        f0 = float(source_time._freq0)
        n_complex = complex(injection_medium.background_index_from_freqs([f0])[0])
    except (AttributeError, NotImplementedError):
        n_complex = None
    if n_complex is not None:
        kz_continuum_at_f0 = (
            (2.0 * np.pi * f0 / C_0) * n_complex * float(np.cos(source.angle_theta))
        )
        compensation = complex(np.exp(-1j * kz_continuum_at_f0 * abs(offset)))
        amp_factor = float(np.abs(compensation))
        phase_shift = float(np.angle(compensation))
        if not (amp_factor == 1.0 and phase_shift == 0.0):
            source_time = source_time.updated_copy(
                amplitude=amp_factor * source_time.amplitude,
                phase=source_time.phase + phase_shift,
            )

    # Note: broadband injection for TFSF not currently supported.
    return PlaneWave(
        size=source_size,
        center=source_center,
        source_time=source_time,
        angle_theta=source.angle_theta,
        angle_phi=source.angle_phi,
        pol_angle=source.pol_angle,
        direction=source.direction,
        num_freqs=source.num_freqs,
        use_colocated_integration=source.use_colocated_integration,
    )


@cached_property
def aux_fields(self: Any) -> list[str]:
    """All aux fields available in the simulation."""
    fields = []
    for medium in self.scene.mediums:
        if medium.nonlinear_spec is not None:
            fields += medium.nonlinear_spec.aux_fields
    return fields


@cached_property
def _fixed_angle_sources(self: Any) -> tuple[SourceType, ...]:
    """List of plane wave sources with ``FixedAngleSpec``."""
    return self._get_periodic_fixed_angle_sources(self.sources)


@cached_property
def _is_periodic_fixed_angle(self: Any) -> bool:
    """Whether the simulation contains a periodic fixed-angle source —
    i.e. a fixed-angle :class:`PlaneWave` with non-zero ``angle_theta``."""
    return len(self._fixed_angle_sources) > 0
