"""Structure-level monitor staging of adjoint surface sample sets.

Geometries generate pure surface quadrature (points, normals, tangents, weights,
scatter metadata) and stay medium-agnostic. This module is the structure-level step
that enriches those sets with a single ``PointCloudSamplingData`` bundle holding
everything point-cloud monitor construction and consumption need beyond the
quadrature itself:

- ``field_query_points`` for the dielectric-path field monitor;
- per-component inside/outside permittivity query points (``MaterialQueryPoints``),
  snapped against each ``eps_ii`` component's native Yee grid;
- PEC staging data (``PECSamplingData``) when the structure-level PEC trigger fires:
  symmetric outside- and inside-snapped per-field-component query points, mean edge
  distances for the singularity correction, per-side per-point PEC masks, and the
  line-integration facts.

Everything is definition-derived. Snapping uses the same kernels as the legacy
volumetric consumption path (``autograd.snapping``), against the simulation grid the
monitors will sample on (the grid-parity contract), so generation-time placement and
the previous data-coordinate snapping are the same arithmetic on the same grid.

PEC detection is deliberately over-inclusive and safe: the structure-level trigger
(own medium PEC, explicit PEC ``background_medium``, PEC simulation medium, or any
AABB-overlapping structure with a PEC medium) only decides whether the payload is
staged and H is recorded; the per-side per-point masks — the effective medium at each
snapped point, precedence-aware against the simulation definition — are what gate
PEC-vs-dielectric integration at consumption.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tidy3d.components.data.structure_loss import _loses_power_at_surface
from tidy3d.components.geometry.base.array import GeometryArray
from tidy3d.components.geometry.base.geometry_group import GeometryGroup
from tidy3d.config import config
from tidy3d.constants import fp_eps
from tidy3d.em.translate.sample_sets import (
    IndexedDataArray,
    MaterialQueryPoints,
    PECSamplingData,
    PECSideSamplingData,
    PointCloudSamplingData,
    PointDataArray,
)

from .derivative_utils import boundary_field_frame
from .snapping import (
    edge_distance_after_snapping,
    nearest_grid_coords,
    snap_coords_to_boundary,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tidy3d.components.geometry.utils import GeometryType
    from tidy3d.components.grid.grid import Grid
    from tidy3d.components.material.types import StructureMediumType
    from tidy3d.components.simulation import Simulation
    from tidy3d.components.structure import Structure
    from tidy3d.em.translate.sample_sets import SurfaceSampleSet

    from .snapping import GridCentersType
    from .spacing import SamplingScanIndex
    from .types import PathType

# permittivity diagonal components live on the corresponding E-component Yee locations
_EPS_COMPONENT_GRID_KEYS = {"xx": "Ex", "yy": "Ey", "zz": "Ez"}
# fraction of the snapping step used to probe which side of the structure a sample faces;
# half a cell clears faceted samples that sit slightly inside a curved surface (e.g. a
# Cylinder's polygon sidewall, ~1e-3 um inside), while composite-interior faces stay inside
_BOUNDARY_PROBE_FRACTION = 0.5
# queries per neighbour-vote block
_VOTE_BLOCK = 16384
# nearest surface samples (within reach) that vote on the side of a point, see ``_SurfaceVote``
_VOTE_NEIGHBORS = 8

# PEC surface sample spacing as a fraction of the finest local grid step: the collar
# attributes cell faces to the nearest sample and the side-snapped boundary sampling reads
# the nearest Yee node, so denser samples re-read the same nodes. Half a step gave the same
# gradients as one step on the PEC suite (box, sheet, polyslab, holes) with 3-4x the data
PEC_SAMPLE_SPACING_CELLS = 1.0
_E_COMPONENT_KEYS = ("Ex", "Ey", "Ez")
_H_COMPONENT_KEYS = ("Hx", "Hy", "Hz")


def _component_grid_centers(grid: Grid, component_key: str) -> dict[str, np.ndarray]:
    """Native Yee grid centers of one field/permittivity component, keyed by dimension."""
    coords = grid[component_key]
    return {dim: np.asarray(getattr(coords, dim)) for dim in "xyz"}


def _point_data_array(values: np.ndarray) -> PointDataArray:
    """Wrap an ``(N, 3)`` array as a coordinate-carrying ``PointDataArray``."""
    return PointDataArray(
        values,
        coords={"index": np.arange(values.shape[0]), "axis": np.arange(values.shape[1])},
    )


def _clamp_to_bounds(points: np.ndarray, simulation: Simulation) -> np.ndarray:
    """Clamp query points into the simulation domain.

    Sample sets may legitimately contain surface points on (or, for snapped queries,
    just beyond) the simulation boundary — structures often extend past the domain.
    The legacy volumetric path sampled these by interpolator edge extrapolation;
    point-cloud monitors reject points outside the domain, so query points clamp to
    the boundary and record the nearest available data instead. Quadrature points,
    weights, and normals are never modified.
    """
    sim_min = np.asarray(simulation.bounds[0], dtype=float)
    sim_max = np.asarray(simulation.bounds[1], dtype=float)
    # non-collapsed dimensions require strict interiority (the simulation-level
    # point-cloud bounds validator uses strict inequalities there); a relative inset
    # of 1e-9 of the domain extent is physically negligible at any sensible scale
    extent = sim_max - sim_min
    inset = np.where(extent > 0, 1e-9 * extent, 0.0)
    return np.clip(points, sim_min + inset, sim_max - inset)


def is_pec_surface(medium: StructureMediumType, simulation: Simulation) -> bool:
    """Whether the simulation solves ``medium`` as a PEC-like surface: a PEC, or a
    non-penetrable ``LossyMetalMedium`` under the surface impedance subpixel method. Under any
    other lossy-metal method the solver treats the metal as a regular conductor, so its shape
    gradient is the dielectric one."""
    return _loses_power_at_surface(medium, simulation)


def _precedence_order(simulation: Simulation) -> list[int]:
    """Structure indices from lowest to highest precedence: by priority, then list order,
    as the simulation resolves overlaps."""
    mode = simulation.structure_priority_mode
    structures = simulation.structures
    return sorted(range(len(structures)), key=lambda i: structures[i]._priority(mode))


def _padded_bounds(bounds_min: np.ndarray, bounds_max: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounds widened by round-off: some geometries' ``inside`` (a PolySlab's) accepts points
    within a tolerance of their boundary, which a bounding-box prefilter must keep."""
    scale = np.maximum(1.0, np.maximum(np.abs(bounds_min), np.abs(bounds_max)))
    padding = np.where(np.isfinite(scale), fp_eps * scale, 0.0)
    return bounds_min - padding, bounds_max + padding


def structure_index_at(
    points: np.ndarray,
    simulation: Simulation,
    order: list[int],
    containments: dict[int, _Containment],
) -> np.ndarray:
    """Index of the last structure in ``order`` containing each of the ``(N, 3)`` points, ``-1``
    for none; with ``_precedence_order``, the structure whose medium the point takes. Each
    structure is tested through its ``_Containment`` from ``containments``, so a group or array
    tests only its members near the points."""
    index = np.full(points.shape[0], -1)
    if not index.size:
        return index
    points_min, points_max = points.min(axis=0), points.max(axis=0)
    for structure_index in order:
        geometry = simulation.structures[structure_index].geometry
        bounds_min, bounds_max = _padded_bounds(*np.asarray(geometry.bounds))
        if np.any(bounds_min > points_max) or np.any(bounds_max < points_min):
            continue
        near = np.flatnonzero(np.all((points >= bounds_min) & (points <= bounds_max), axis=1))
        if near.size:
            inside = np.asarray(
                _containment(geometry, containments).inside(points[near]), dtype=bool
            )
            index[near[inside]] = structure_index
    return index


def sheet_opened_at(
    points: np.ndarray, axis: int, half: np.ndarray, sheet_index: int, simulation: Simulation
) -> np.ndarray:
    """Whether a structure of higher precedence than the zero-thickness PEC sheet
    ``simulation.structures[sheet_index]`` replaces it at ``points`` on its plane with a
    non-PEC medium.

    The structure must hold both sides of the sheet, ``half`` away along ``axis``, as an
    opening cut through the sheet does; one resting on the sheet holds one side only and
    leaves the sheet in place.
    """
    order = _precedence_order(simulation)
    below, above = points.copy(), points.copy()
    below[:, axis] -= half
    above[:, axis] += half
    opened = np.zeros(points.shape[0], dtype=bool)
    for index in order[order.index(sheet_index) + 1 :]:
        cover = simulation.structures[index]
        holds = cover.geometry.inside(*below.T) & cover.geometry.inside(*above.T)
        opened[holds] = not is_pec_surface(cover.medium, simulation)
    return opened


def _pec_trigger_is_unconditional(structure: Structure, simulation: Simulation) -> bool:
    """PEC triggers that keep the payload even when every sampled mask is zero.

    The structure's own PEC medium, an explicit PEC ``background_medium`` hint, and a
    PEC simulation medium all assert PEC contact independently of the mask samples
    (the hint exists precisely for exactly-touching ambiguity that node-sampled masks
    can miss), so their payload is never pruned.
    """
    if is_pec_surface(structure.medium, simulation):
        return True
    if structure._background_medium is not None and is_pec_surface(
        structure._background_medium, simulation
    ):
        return True
    return is_pec_surface(simulation.medium, simulation)


def _overlapping_structures(structure: Structure, scan_index: SamplingScanIndex) -> list[Structure]:
    """Structures whose bounding box overlaps this structure's (cheap AABB prefilter)."""
    bounds_min, bounds_max = np.asarray(structure.geometry.bounds)
    overlaps = np.all(scan_index.bounds_min <= bounds_max, axis=1) & np.all(
        scan_index.bounds_max >= bounds_min, axis=1
    )
    return [
        candidate for candidate, overlapping in zip(scan_index.structures, overlaps) if overlapping
    ]


def _pec_trigger_from_neighbors(
    structure: Structure, simulation: Simulation, scan_index: SamplingScanIndex
) -> bool:
    """Whether any PEC structure's bounding box overlaps this structure's.

    A cheap prefilter rather than exact geometry intersection: over-inclusion here is
    resolved after mask computation (``stage_sample_sets`` prunes the payload when
    every sampled mask is zero), so a false positive costs generation-time work,
    never extra recorded data.
    """
    return any(
        is_pec_surface(candidate.medium, simulation)
        for candidate in _overlapping_structures(structure, scan_index)
    )


def _fully_anisotropic_trigger(
    structure: Structure, simulation: Simulation, scan_index: SamplingScanIndex
) -> bool:
    """Whether a fully anisotropic medium can sit on either side of this interface.

    Mirrors the PEC trigger's over-inclusive shape: the structure's own medium, an
    explicit ``background_medium`` hint, the simulation medium, or any
    AABB-overlapping structure. Shape gradients evaluate the interface formula with
    diagonal permittivity components only (both the point-cloud and the legacy
    volumetric path), so a hit here surfaces the diagonal-approximation warning at
    collection; over-inclusion costs a warning, never gradients.
    """
    media = [structure.medium, simulation.medium]
    if structure._background_medium is not None:
        media.append(structure._background_medium)
    media.extend(candidate.medium for candidate in _overlapping_structures(structure, scan_index))
    return any(medium.is_fully_anisotropic for medium in media)


def _metal_like_trigger(
    structure: Structure,
    simulation: Simulation,
    scan_index: SamplingScanIndex,
    frequencies: list[float],
) -> bool:
    """Whether an undeclared metal-like medium can sit at this interface.

    Same over-inclusive candidate set as the PEC and anisotropy triggers. A medium
    whose real permittivity at the adjoint frequencies falls below
    ``config.adjoint.pec_detection_threshold`` behaves PEC-like at the boundary,
    but only media solved as a PEC-like surface (see :func:`is_pec_surface`) receive PEC
    handling — so a hit here (on a
    structure with no PEC payload staged) surfaces the dielectric-only-approximation
    warning at collection, matching the legacy consumption-time warning.
    """
    media = [structure.medium, simulation.medium]
    if structure._background_medium is not None:
        media.append(structure._background_medium)
    media.extend(candidate.medium for candidate in _overlapping_structures(structure, scan_index))
    freqs = np.asarray(frequencies)
    threshold = config.adjoint.pec_detection_threshold
    for medium in media:
        if is_pec_surface(medium, simulation):
            continue
        if np.min(np.asarray(medium.eps_model(freqs)).real) < threshold:
            return True
    return False


def effective_is_pec_at_points(
    points: np.ndarray,
    simulation: Simulation,
    scan_index: SamplingScanIndex,
) -> np.ndarray:
    """Per-point PEC mask of the effective medium at ``points`` (``(N, 3)``).

    Precedence-aware against the simulation definition: the last volumetric structure
    containing a point decides its medium, falling back to the simulation medium.
    Returns a float array (``1.0`` where PEC) matching the legacy detection's dtype.
    """
    mask = np.full(points.shape[0], float(is_pec_surface(simulation.medium, simulation)))
    points_min, points_max = points.min(axis=0), points.max(axis=0)
    for candidate, cand_min, cand_max in zip(
        scan_index.structures, scan_index.bounds_min, scan_index.bounds_max
    ):
        candidate_min, candidate_max = _padded_bounds(cand_min, cand_max)
        if np.any(candidate_min > points_max) or np.any(candidate_max < points_min):
            continue
        candidate_mask = np.all((points >= candidate_min) & (points <= candidate_max), axis=1)
        candidate_indices = np.flatnonzero(candidate_mask)
        if candidate_indices.size == 0:
            continue
        inside = _containment(candidate.geometry, scan_index.containments).inside(
            points[candidate_indices]
        )
        if np.any(inside):
            mask[candidate_indices[inside]] = float(is_pec_surface(candidate.medium, simulation))
    return mask


class _SurfaceVote:
    """Cheap containment for points near a surface, decided by the surface's own samples.

    The ``_VOTE_NEIGHBORS`` samples ``q`` nearest to a point, within its reach, vote with the
    sign of ``(point - q) . n_q``, the side of q's tangent plane the point is on. Near a smooth
    surface those planes agree with the true surface; near an edge or corner they disagree, and
    such points are left to the exact test. Only valid when the samples cover the whole surface
    near the points, as a TriangleMesh's single surface sample set does.

    Polling the nearest samples instead of every sample within reach is an approximation: it
    can decide a point whose farther voters would have disagreed. Next to an edge the nearest
    samples lie on the face closest to the point, and that face's plane gives the right side,
    so the decided sides matched the all-sample vote on every mesh tested (a flat lens, acute
    cones, a pyramid, thin plates, concave rings). It could fail where no single face decides
    the side, at vertices, or where features are thinner than the sample spacing.
    """

    def __init__(self, points: np.ndarray, normals: np.ndarray) -> None:
        from scipy.spatial import cKDTree

        self.points = points
        self.normals = normals
        self.tree = cKDTree(points)
        nearest = self.tree.query(points, k=2)[0][:, 1] if len(points) > 1 else np.zeros(1)
        self.spacing = float(np.median(nearest))

    def inside(
        self, containment: _Containment, points: np.ndarray, origins: np.ndarray
    ) -> np.ndarray:
        """Containment of ``points``, each offset from the surface sample at ``origins``."""
        reach = np.linalg.norm(points - origins, axis=1) + 2 * self.spacing
        inside = np.zeros(len(points), dtype=bool)
        undecided = np.zeros(len(points), dtype=bool)
        # blocks bound the neighbour lists held at once: a dense mesh has many samples within reach
        for start in range(0, len(points), _VOTE_BLOCK):
            block = slice(start, start + _VOTE_BLOCK)
            inside[block], undecided[block] = self._vote(points[block], reach[block])
        if undecided.any():
            inside[undecided] = containment.inside(points[undecided])
        return inside

    def _vote(self, points: np.ndarray, reach: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unanimous-vote containment and the mask of points whose voters disagree (or are missing)."""
        distance, nearest = self.tree.query(
            points, k=_VOTE_NEIGHBORS, distance_upper_bound=float(reach.max()) * (1 + 1e-12)
        )
        owner, column = np.nonzero(distance <= reach[:, None])
        voters = nearest[owner, column]
        counts = np.bincount(owner, minlength=len(points))
        signed = np.einsum("pj,pj->p", points[owner] - self.points[voters], self.normals[voters])
        votes_inside = np.bincount(owner, weights=signed < 0, minlength=len(points))
        votes_outside = np.bincount(owner, weights=signed > 0, minlength=len(points))
        inside = (votes_inside == counts) & (counts > 0)
        undecided = ~(inside | ((votes_outside == counts) & (counts > 0)))
        return inside, undecided


class _Containment:
    """``geometry.inside`` for one structure, testing only group members near the points.

    One staged sample set covers one small surface patch, while ``GeometryGroup.inside`` tests
    every member, and ``GeometryArray.inside`` every copy. Nested groups and arrays are flattened
    once into their members and copies and their bounds stacked (see ``_padded_bounds``); each
    query selects the members whose bounds overlap the points with one vectorized scan, so
    only nearby members run the exact test.
    """

    def __init__(self, geometry: GeometryType) -> None:
        self.geometry = geometry
        self.members = (
            list(self._flatten(geometry))
            if isinstance(geometry, GeometryGroup | GeometryArray)
            else []
        )
        if self.members:
            bounds = np.asarray([member.bounds for member in self.members], dtype=float)
            self.members_min, self.members_max = _padded_bounds(bounds[:, 0], bounds[:, 1])

    @classmethod
    def _flatten(cls, geometry: GeometryType) -> Iterator[GeometryType]:
        if isinstance(geometry, GeometryArray):
            geometry = geometry._geometry_group
        if not isinstance(geometry, GeometryGroup):
            yield geometry
            return
        for member in geometry.geometries:
            yield from cls._flatten(member)

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Whether each of the ``(N, 3)`` points is inside the structure's geometry."""
        if not self.members:
            return np.asarray(self.geometry.inside(*points.T))
        # each query scans all member bounds, ~0.4 s of 13 s staging at 1225 members;
        # a KD-tree on member centers would help if groups reach ~10k members
        near = np.flatnonzero(
            np.all(self.members_min <= points.max(axis=0), axis=1)
            & np.all(self.members_max >= points.min(axis=0), axis=1)
        )
        inside = np.zeros(len(points), dtype=bool)
        for index in near:
            inside |= np.asarray(self.members[index].inside(*points.T))
        return inside


def _containment(geometry: GeometryType, containments: dict[int, _Containment]) -> _Containment:
    """``geometry``'s ``_Containment`` from ``containments``, built on first use: staging tests
    every sample set against the same structures, and a group or array has a bounds stack to
    build. The entry holds ``geometry``, so its ``id`` cannot be reused while cached."""
    containment = containments.get(id(geometry))
    if containment is None:
        containment = containments[id(geometry)] = _Containment(geometry)
    return containment


def _inside_near_surface(
    containment: _Containment,
    points: np.ndarray,
    origins: np.ndarray,
    vote: _SurfaceVote | None,
) -> np.ndarray:
    """Containment of points offset from surface samples, by vote where one is available."""
    if vote is None:
        return containment.inside(points)
    return vote.inside(containment, points, origins)


def _side_probes(
    points: np.ndarray,
    normals: np.ndarray,
    grid_centers: GridCentersType,
    containment: _Containment,
    vote: _SurfaceVote | None = None,
) -> dict[str, np.ndarray]:
    """Whether the structure contains a point just behind (``in``) and ahead (``out``) of each sample.

    A sample is on a boundary of the structure where the two differ. An operand face of a
    clip operation can face into the result (a difference's subtracted face), so either side
    may be the inside. Surfaces interior to the structure (e.g. a union operand's face inside
    the other operand) match on both sides, and their permittivity must stay matching.
    """
    return {
        side: _inside_near_surface(
            containment,
            snap_coords_to_boundary(
                points, normals, grid_centers, is_outside, _BOUNDARY_PROBE_FRACTION
            ),
            points,
            vote,
        )
        for side, is_outside in (("in", False), ("out", True))
    }


def side_structure_pairs(
    surfaces: list[tuple[np.ndarray, np.ndarray]], simulation: Simulation, own: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per sample set ``(points, normals)`` of structure ``own``, structure indices ``(N, 2, 2)``,
    ``-1`` for none: at each sample, the media touching the surface on its ``-normal`` and
    ``+normal`` sides, repeated for both rows of the shape kernel's pair of one-sided jumps; and
    which samples are hidden, ``(N,)``.

    The surface carries the jump between the media touching it, as if the medium across it
    yielded. A face abutting another structure's face thus moves their shared interface, as for
    a stack of touching layers whose thicknesses are traced with their centers held. Two traced
    faces that coincide and move together each carry that jump, so a parameterization should
    trace a shared interface on one of them. Where a structure of higher precedence covers
    ``own``'s side of the face, the face is hidden: moving it changes nothing, whatever the
    covering medium, so the kernel leaves those samples inactive.

    Each side is looked up a thousandth of the side probe's offset off the sample, doubling up to
    the probe until ``own`` holds one side and not the other: a faceted sample sits slightly
    inside a curved surface, while an exact one resolves at once, even on a sub-cell layer. A
    mesh's samples lie on its own flat facets, whose outward normals give the sides. Each set is
    one local batch, so a group or array, traced or a neighbour, tests only its members near
    that set.
    """
    from tidy3d.components.geometry.mesh import TriangleMesh

    order = _precedence_order(simulation)
    # precedence rank per structure index; the extra last entry ranks ``-1``, no structure
    rank = np.full(len(order) + 1, -1)
    rank[order] = np.arange(len(order))
    others = [i for i in order if i != own]
    geometry = simulation.structures[own].geometry
    containments: dict[int, _Containment] = {}
    containment = _containment(geometry, containments)
    mesh = isinstance(geometry, TriangleMesh)
    centers = _component_grid_centers(simulation.grid, "Ex")

    def pairs_of(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        reach = np.linalg.norm(
            snap_coords_to_boundary(points, normals, centers, True, _BOUNDARY_PROBE_FRACTION)
            - points,
            axis=1,
        )
        offset = 1e-3 * reach
        holds = np.zeros((points.shape[0], 2), dtype=bool)
        holds[:, 0] = mesh
        pending = np.arange(0 if mesh else points.shape[0])
        while pending.size:
            for column, sign in enumerate((-1, 1)):
                shifted = points[pending] + sign * offset[pending, None] * normals[pending]
                holds[pending, column] = containment.inside(shifted)
            pending = pending[
                (holds[pending, 0] == holds[pending, 1]) & (offset[pending] < reach[pending])
            ]
            offset[pending] = np.minimum(2 * offset[pending], reach[pending])
        touching, hidden = [], np.zeros(points.shape[0], dtype=bool)
        for column, sign in enumerate((-1, 1)):
            shifted = points + sign * offset[:, None] * normals
            removed = structure_index_at(shifted, simulation, others, containments)
            filled = np.where(rank[removed] > rank[own], removed, own)
            hidden |= holds[:, column] & (filled != own)
            touching.append(np.where(holds[:, column], filled, removed))
        return np.repeat(np.stack(touching, axis=1)[:, None, :], 2, axis=1), hidden

    return [pairs_of(points, normals) for points, normals in surfaces]


def _keep_queries_on_side(
    points: np.ndarray,
    queries: dict[str, np.ndarray],
    grid_centers: GridCentersType,
    probes: dict[str, np.ndarray],
    containment: _Containment,
    vote: _SurfaceVote | None = None,
) -> dict[str, np.ndarray]:
    """Give boundary samples with a node on the wrong side the nearest valid sample's queries.

    Permittivity is recorded at the grid node nearest each query. Snapping follows each
    sample's own face normal, so next to an acute or curved edge that node can lie across
    the adjacent face, on the other side of the structure. Both sides move together: moving
    only the wrong one leaves the other node past the adjacent face, where it reads a third
    medium, so two structures sharing the face would see different contrasts there.
    """
    boundary = probes["in"] != probes["out"]
    wrong = np.zeros_like(boundary)
    for side, query in queries.items():
        nodes = nearest_grid_coords(grid_centers, query)
        wrong |= _inside_near_surface(containment, nodes, points, vote) != probes[side]
    wrong &= boundary
    valid = np.flatnonzero(boundary & ~wrong)
    if not wrong.any() or valid.size == 0:
        return queries
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(points[valid]).query(points[wrong])
    donors = valid[nearest]
    reverse = probes["in"][wrong] != probes["in"][donors]
    moved = {}
    for side, query in queries.items():
        other_side = "out" if side == "in" else "in"
        moved[side] = query.copy()
        moved[side][wrong] = np.where(reverse[:, None], queries[other_side][donors], query[donors])
    return moved


def _material_query_points(
    points: np.ndarray,
    normals: np.ndarray,
    grid: Grid,
    snapping_fraction: float,
    simulation: Simulation,
    containment: _Containment,
) -> MaterialQueryPoints:
    """Per-component inside/outside permittivity query points for one sample set."""
    from tidy3d.components.geometry.mesh import TriangleMesh

    # a mesh's single sample set covers its whole surface, so its samples can vote on sides
    vote = _SurfaceVote(points, normals) if isinstance(containment.geometry, TriangleMesh) else None
    query_points = {}
    probes = None
    for component, grid_key in _EPS_COMPONENT_GRID_KEYS.items():
        grid_centers = _component_grid_centers(grid, grid_key)
        if probes is None:
            probes = _side_probes(points, normals, grid_centers, containment, vote)
        queries = {
            side: _clamp_to_bounds(
                snap_coords_to_boundary(
                    spatial_coords=points,
                    normals=normals,
                    grid_centers=grid_centers,
                    is_outside=is_outside,
                    snapping_fraction=snapping_fraction,
                ),
                simulation,
            )
            for side, is_outside in (("in", False), ("out", True))
        }
        kept = _keep_queries_on_side(points, queries, grid_centers, probes, containment, vote)
        for side, query in kept.items():
            query_points[f"{side}_{component}"] = _point_data_array(query)
    return MaterialQueryPoints(**query_points)


def _pec_side_sampling_data(
    points: np.ndarray,
    normals: np.ndarray,
    is_outside: bool,
    simulation: Simulation,
    scan_index: SamplingScanIndex,
    grid: Grid,
    snapping_fraction: float,
    material_query_points: MaterialQueryPoints,
) -> PECSideSamplingData:
    """One-sided PEC staging payload: per-component points, edge distances, mask."""
    field_points: dict[str, PointDataArray] = {}
    edge_distances: dict[str, list[np.ndarray]] = {"e": [], "h": []}
    for component_key in (*_E_COMPONENT_KEYS, *_H_COMPONENT_KEYS):
        grid_centers = _component_grid_centers(grid, component_key)
        snapped = snap_coords_to_boundary(
            spatial_coords=points,
            normals=normals,
            grid_centers=grid_centers,
            is_outside=is_outside,
            snapping_fraction=snapping_fraction,
        )
        # place the query point ON the grid node the legacy nearest lookup resolves
        # to: the point-cloud monitor records trilinear interpolation, and trilinear
        # at a node is exactly that node's raw value (nearest semantics, bit-exact)
        field_points[component_key.lower()] = _point_data_array(
            _clamp_to_bounds(nearest_grid_coords(grid_centers, snapped), simulation)
        )
        edge_distances[component_key[0].lower()].append(
            edge_distance_after_snapping(
                spatial_coords=points, grid_centers=grid_centers, adjusted_coords=snapped
            )
        )

    # the mask reproduces the legacy detection exactly: legacy reads the eps VALUE at
    # the grid node its nearest lookup samples, so the effective-medium query must be
    # made at that node's coordinates (not the biased query point, whose containment
    # can differ near edges); per eps component, max-reduced. The three components'
    # node points are classified in one concatenated batch: the classification is
    # per-point, so batching preserves the masks exactly while running the
    # candidate-structure traversal once per side instead of once per component
    side = "out" if is_outside else "in"
    component_node_points = [
        nearest_grid_coords(
            _component_grid_centers(grid, grid_key),
            np.asarray(getattr(material_query_points, f"{side}_{component}").values, dtype=float),
        )
        for component, grid_key in _EPS_COMPONENT_GRID_KEYS.items()
    ]
    stacked_mask = effective_is_pec_at_points(
        np.concatenate(component_node_points, axis=0), simulation, scan_index
    )
    pec_mask = np.maximum.reduce(np.split(stacked_mask, len(component_node_points)))

    index_coords = {"index": np.arange(points.shape[0])}
    return PECSideSamplingData(
        **field_points,
        edge_distance_e=IndexedDataArray(np.mean(edge_distances["e"], axis=0), coords=index_coords),
        edge_distance_h=IndexedDataArray(np.mean(edge_distances["h"], axis=0), coords=index_coords),
        pec_mask=IndexedDataArray(pec_mask, coords=index_coords),
    )


def _pec_sampling_data(
    sample_set: SurfaceSampleSet,
    structure: Structure,
    simulation: Simulation,
    scan_index: SamplingScanIndex,
    grid: Grid,
    snapping_fraction: float,
    material_query_points: MaterialQueryPoints,
) -> PECSamplingData:
    """PEC staging payload for one non-empty sample set of a PEC-triggered structure.

    Both sides are staged symmetrically: PEC consumption samples outside-snapped for a
    PEC structure's own gradient and inside-snapped when PEC surrounds a dielectric
    structure or seams PEC-to-PEC.
    """
    points = np.asarray(sample_set.points.values, dtype=float)
    normals, _, _ = boundary_field_frame(sample_set, simulation.bounds)

    side_kwargs = {
        "points": points,
        "normals": normals,
        "simulation": simulation,
        "scan_index": scan_index,
        "grid": grid,
        "snapping_fraction": snapping_fraction,
        "material_query_points": material_query_points,
    }

    return PECSamplingData(
        outside=_pec_side_sampling_data(is_outside=True, **side_kwargs),
        inside=_pec_side_sampling_data(is_outside=False, **side_kwargs),
        flat_perp_dims=sample_set.pec_flat_perp_dims,
    )


def stage_sample_sets(
    sample_sets: dict[PathType, SurfaceSampleSet],
    structure: Structure,
    simulation: Simulation,
    scan_index: SamplingScanIndex,
    grid: Grid,
) -> dict[PathType, SurfaceSampleSet]:
    """Enrich one structure's sample sets with the monitor staging payload.

    Empty sets pass through untouched (they stage no monitors and consumption skips
    them); every non-empty set gains a ``PointCloudSamplingData`` bundle: field and
    material query points, plus PEC sampling data when the structure-level PEC
    trigger fires. A payload staged only because of the bounding-box neighbor
    prefilter is pruned again when every sampled mask is zero: the masks gate
    PEC-vs-dielectric integration, so all-zero masks make the PEC contribution
    exactly zero and pruning changes recorded data volume, never gradients.
    """
    snapping_fraction = config.adjoint.boundary_snapping_fraction
    pec_unconditional = _pec_trigger_is_unconditional(structure, simulation)
    pec_triggered = pec_unconditional or _pec_trigger_from_neighbors(
        structure, simulation, scan_index
    )
    containment = _containment(structure.geometry, scan_index.containments)

    staged = {}
    for key, sample_set in sample_sets.items():
        if sample_set.num_points == 0:
            staged[key] = sample_set
            continue

        points = np.asarray(sample_set.points.values, dtype=float)
        normals, _, _ = boundary_field_frame(sample_set, simulation.bounds)
        material_query_points = _material_query_points(
            points=points,
            normals=normals,
            grid=grid,
            snapping_fraction=snapping_fraction,
            simulation=simulation,
            containment=containment,
        )
        pec_sampling = None
        if pec_triggered:
            pec_sampling = _pec_sampling_data(
                sample_set=sample_set,
                structure=structure,
                simulation=simulation,
                scan_index=scan_index,
                grid=grid,
                snapping_fraction=snapping_fraction,
                material_query_points=material_query_points,
            )

        staged[key] = sample_set.updated_copy(
            staging=PointCloudSamplingData(
                field_query_points=_point_data_array(_clamp_to_bounds(points, simulation)),
                material_query_points=material_query_points,
                pec_sampling=pec_sampling,
            ),
        )

    if pec_triggered and not pec_unconditional:
        any_pec_mask = any(
            np.any(sample_set.staging.pec_sampling.outside.pec_mask.values > 0)
            or np.any(sample_set.staging.pec_sampling.inside.pec_mask.values > 0)
            for sample_set in staged.values()
            if sample_set.staging is not None and sample_set.staging.pec_sampling is not None
        )
        if not any_pec_mask:
            # the bounding-box prefilter over-included: no sampled point ever sees
            # PEC, so drop the payload (and with it the twelve per-component PEC
            # monitors this structure would otherwise stage)
            staged = {
                key: (
                    sample_set
                    if sample_set.staging is None
                    else sample_set.updated_copy(
                        staging=sample_set.staging.updated_copy(pec_sampling=None)
                    )
                )
                for key, sample_set in staged.items()
            }
    return staged


def pec_sample_spacing(
    grid: Grid, bounds: tuple, spacing: float, skip: tuple[int, ...] = ()
) -> float:
    """Surface sample spacing for a PEC structure: the finest local grid step.

    The adaptive (material-derived) ``spacing`` collapses to its floor for bulk PEC, orders
    of magnitude below the grid, where sampling denser than the grid only multiplies the
    staged point-cloud data; but its material scan misses a zero-thickness PEC sheet and
    keeps a vacuum spacing of a tenth of a wavelength there, leaving a polygon sheet's
    edges a few samples each. The grid sets the spacing either way; ``spacing`` is only
    the fallback when no grid cell touches ``bounds``. Axes in ``skip`` (a 2D simulation's
    zero-size axis, whose single cell can be set arbitrarily fine) are left out.
    """
    finest = min(
        (
            float(np.min(widths[touching]))
            for axis, (widths, touching) in enumerate(grid_widths_near(grid, bounds))
            if axis not in skip and np.any(touching)
        ),
        default=None,
    )
    return spacing if finest is None else PEC_SAMPLE_SPACING_CELLS * finest


def grid_widths_near(grid: Grid, bounds: tuple) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per axis, the grid's cell widths and which cells overlap ``bounds`` or neighbor it."""
    bounds_min, bounds_max = (np.asarray(b, dtype=float) for b in bounds)
    near = []
    for axis, dim in enumerate("xyz"):
        centers = np.asarray(getattr(grid.centers, dim), dtype=float)
        widths = np.asarray(getattr(grid.sizes, dim), dtype=float)
        touching = (centers + widths >= bounds_min[axis]) & (centers - widths <= bounds_max[axis])
        near.append((widths, touching))
    return near
