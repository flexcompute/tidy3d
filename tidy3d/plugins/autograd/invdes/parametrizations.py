from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import autograd.numpy as np
from autograd import value_and_grad
from flexcompute.em.numerical.raw.spatial import active_spacing
from pydantic import Field, NonNegativeFloat, model_validator
from scipy.optimize import minimize

from tidy3d import log
from tidy3d.components.autograd.functions import _straight_through_clip
from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.components.grid.grid import Coords
from tidy3d.plugins.autograd.constants import BETA_DEFAULT, ETA_DEFAULT
from tidy3d.plugins.autograd.types import KernelType, PaddingType, ProjectionType

from .filters import make_filter
from .projections import _validate_smoothed_projection_shape, smoothed_projection, tanh_projection
from .symmetries import MirrorSymmetry, expand_mirror_symmetry

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from numpy.typing import NDArray

    import tidy3d as td
    from tidy3d.compat import Self


# eq=False: a generated __eq__ would compare arrays and raise.
@dataclass(frozen=True, eq=False)
class FilterAndProjectResult:
    """One filter-and-project pass: its fields and the settings it ran with.

    ``filtered`` and ``projected`` cover the grid after mirror-symmetry expansion;
    ``design`` crops ``projected`` back to the input grid and equals what
    :meth:`FilterAndProject.__call__` returns. ``beta`` and ``eta`` are the values the pass
    used, call-time overrides included.
    """

    filtered: NDArray
    projected: NDArray
    crop_slices: tuple[slice, ...]
    beta: float
    eta: float
    parametrization: FilterAndProject

    @property
    def design(self) -> NDArray:
        """The projected density on the input grid."""
        return self.projected[self.crop_slices]


class FilterAndProject(Tidy3dBaseModel):
    """Combine filtering with tanh projection or 2D subpixel-smoothed projection."""

    radius: float | tuple[float, ...] | None = Field(
        default=None,
        title="Radius",
        description="The radius of the kernel. May be omitted when using size_px.",
    )
    dl: float | tuple[float, ...] | None = Field(
        default=None,
        title="Grid Spacing",
        description="The grid spacing. With size_px and no dl, SSP uses pixel coordinates "
        "with unit spacing (scaling_factor=1.0).",
    )
    size_px: int | tuple[int, ...] | None = Field(
        default=None,
        title="Size in Pixels",
        description="The size of the kernel in pixels.",
    )
    beta: NonNegativeFloat = Field(
        default=BETA_DEFAULT,
        title="Beta",
        description="Steepness of the projection, including infinity for SSP.",
    )
    eta: NonNegativeFloat = Field(
        default=ETA_DEFAULT,
        title="Eta",
        description="The midpoint of the projection.",
    )
    filter_type: KernelType = Field(
        default="conic",
        title="Filter Type",
        description="The type of filter to create.",
    )
    projection: ProjectionType = Field(
        default="tanh",
        title="Projection",
        description="Projection applied after filtering: 'tanh', first-order 'ssp1', or "
        "Hessian-regularized 'ssp2'. SSP requires a uniform grid and two non-singleton axes "
        "with at least two samples for SSP1 or three samples for SSP2. Periodic SSP "
        "requires at least three samples along each axis.",
    )
    padding: PaddingType = Field(
        default="reflect",
        title="Padding",
        description="The padding mode to use for filtering. With 'wrap', SSP spatial "
        "differences are also periodic.",
    )
    symmetry: MirrorSymmetry | None = Field(
        default=None,
        title="Mirror Symmetry",
        description="Optional per-axis mirror symmetry applied by expanding the array across "
        "selected low or high boundaries before filtering and projection.",
    )

    @model_validator(mode="after")
    def _validate_filter_configuration(self) -> Self:
        """Require a pixel kernel size or a complete physical filter specification."""
        if self.size_px is None and (self.radius is None or self.dl is None):
            self._raise_validation_error_at_loc(
                "Either 'size_px' or both 'radius' and 'dl' must be provided.", "size_px"
            )
        return self

    def __call__(
        self, array: NDArray, beta: float | None = None, eta: float | None = None
    ) -> NDArray:
        """Apply the filter and projection to an input array.

        Parameters
        ----------
        array : np.ndarray
            The input array to filter and project.
        beta : float = None
            The projection steepness. If None, uses the instance's beta.
        eta : float = None
            The projection midpoint. If None, uses the instance's eta.

        Returns
        -------
        np.ndarray
            The filtered and projected array.
        """
        return self.evaluate(array, beta, eta).design

    def evaluate(
        self, array: NDArray, beta: float | None = None, eta: float | None = None
    ) -> FilterAndProjectResult:
        """Filter and project like ``__call__``, keeping the intermediate fields and settings.

        Penalties such as :class:`.LengthScaleConstraint` take this result, so they see the
        projection that produced the design, including the ``beta`` and ``eta`` overrides.

        Parameters
        ----------
        array : np.ndarray
            The input array to filter and project.
        beta : float = None
            The projection steepness. If None, uses the instance's beta.
        eta : float = None
            The projection midpoint. If None, uses the instance's eta.

        Returns
        -------
        :class:`.FilterAndProjectResult`
            The filtered and projected fields with the settings used.
        """
        crop_slices = tuple(slice(None) for _ in range(array.ndim))
        working_array = array
        if self.symmetry is not None:
            working_array, crop_slices = expand_mirror_symmetry(array, symmetry=self.symmetry)

        if self.projection != "tanh":
            _validate_smoothed_projection_shape(
                tuple(size for size in working_array.shape if size != 1),
                order=1 if self.projection == "ssp1" else 2,
                periodic=self.padding == "wrap",
            )
            spacing = active_spacing(self.dl, working_array.shape)
            if not np.all(np.isfinite(spacing) & (spacing > 0)):
                raise ValueError("SSP projections require finite, positive grid spacing.")
            if not np.allclose(spacing, spacing[0], rtol=1e-12, atol=0):
                raise ValueError(
                    "SSP projections require equal grid spacing along the non-singleton axes."
                )

        filter_instance = make_filter(
            radius=self.radius,
            dl=self.dl,
            size_px=self.size_px,
            filter_type=self.filter_type,
            padding=self.padding,
        )
        filtered = filter_instance(working_array)
        beta = beta if beta is not None else self.beta
        eta = eta if eta is not None else self.eta
        if self.projection == "tanh":
            projected = tanh_projection(filtered, beta, eta)
        else:
            projected = smoothed_projection(
                np.squeeze(filtered),
                beta,
                eta,
                scaling_factor=float(spacing[0]),
                order=1 if self.projection == "ssp1" else 2,
                periodic=self.padding == "wrap",
            ).reshape(filtered.shape)
        clip_projected = _straight_through_clip(projected, a_min=0.0, a_max=1.0)
        return FilterAndProjectResult(filtered, clip_projected, crop_slices, beta, eta, self)


def make_filter_and_project(
    radius: float | tuple[float, ...] | None = None,
    dl: float | tuple[float, ...] | None = None,
    *,
    size_px: int | tuple[int, ...] | None = None,
    beta: float = BETA_DEFAULT,
    eta: float = ETA_DEFAULT,
    filter_type: KernelType = "conic",
    padding: PaddingType = "reflect",
    symmetry: MirrorSymmetry | None = None,
    projection: ProjectionType = "tanh",
) -> Callable:
    """Create a function that filters and projects an array.

    See Also
    --------
    :func:`~parametrizations.FilterAndProject`.
    """
    return FilterAndProject(
        radius=radius,
        dl=dl,
        size_px=size_px,
        beta=beta,
        eta=eta,
        filter_type=filter_type,
        padding=padding,
        symmetry=symmetry,
        projection=projection,
    )


def initialize_params_from_simulation(
    sim: td.Simulation,
    param_to_structure: Callable[..., td.Structure],
    params0: np.ndarray,
    *,
    freq: float | None = None,
    outside_handling: Literal["extrapolate", "mask", "nan"] = "mask",
    maxiter: int = 100,
    bounds: tuple[float | None, float | None] = (0.0, 1.0),
    rel_improve_tol: float = 1e-3,
    verbose: bool = False,
    **param_kwargs: Any,
) -> np.ndarray:
    """Initialize design parameters to match base simulation permittivity in a region.

    Builds an objective that compares the base simulation's permittivity against
    the permittivity generated by a user‑supplied
    parameterization and minimizes the relative L2 error using L‑BFGS‑B.

    Notes
    -----
    - The simulation is not modified. If you need finer sampling inside the design
      region, add a :class:`.MeshOverrideStructure` to ``sim.grid_spec`` first.
    - The callable ``param_to_structure`` controls the parameterization and must return
      a :class:`.Structure` (typically with a :class:`.CustomMedium`). Its permittivity
      dataset (and coordinates) defines the grid used for comparison.
    - The base simulation permittivity is sampled once on an extended subgrid covering
      the design geometry and then interpolated onto the design region coordinates
      using coordinate-aware interpolation (no per-iteration interpolation).
    - Early stopping uses a single knob ``rel_improve_tol``; optimization stops once the
      relative improvement over a small fixed window falls below this value.
    - If the design coordinates do not include the design geometry center, centered
      symmetric features can look half-cell shifted or kinked after initialization.
      This commonly happens with an even number of pixels across a centered design region.
    - Points outside the base‑epsilon coverage can be handled via ``outside_handling``:
      ``'extrapolate'`` (use nearest extrapolation, default in earlier versions),
      ``'mask'`` (ignore outside points using a coverage mask; default), or
      ``'nan'`` (non‑extended grid; treat outside as NaN and ignore in the loss).

    Parameters
    ----------
    sim : :class:`.Simulation`
        Base simulation without the design structure.
    param_to_structure : Callable[..., :class:`.Structure`]
        Function mapping parameters to a :class:`.Structure` whose medium permittivity is used
        for comparison. Any extra keyword arguments passed to this initializer are forwarded to
        ``param_to_structure``.
    params0 : :class:`numpy.ndarray`
        Initial parameter array (2D or 3D). Values may take any range, consistent with ``bounds``
        and the expectations of ``param_to_structure``.
    maxiter : int = 100
        Maximum number of L‑BFGS‑B iterations.
    freq : float, optional
        Frequency at which permittivity is evaluated. If ``None``, uses infinite frequency.
    outside_handling : {"extrapolate", "mask", "nan"} = "mask"
        Strategy for points where design coordinates fall outside the sampled base epsilon:
        - "extrapolate": include them using nearest extrapolation.
        - "mask": include only points within the coverage bounds of ``sim.epsilon`` on the
          extended subgrid.
        - "nan": sample on a non‑extended subgrid and ignore points where interpolation returns NaN.
    bounds : tuple[float | None, float | None] = (0.0, 1.0)
        Element‑wise parameter bounds, e.g. ``(0.0, 1.0)`` or ``(-1.0, 1.0)``. Use ``None`` to
        indicate an unbounded side.
    rel_improve_tol : float = 1e-3
        Early‑stop tolerance on relative improvement over a small window.
    verbose : bool = False
        If ``True``, prints SciPy optimizer messages.

    Returns
    -------
    :class:`numpy.ndarray`
        Optimized parameters with the same shape as ``params0``.

    Examples
    --------
    Initialize a small parameter array in a 2D simulation using a minimal,
    differentiable parameterization that maps parameters to a permittivity field.

    >>> import autograd.numpy as np
    >>> import tidy3d as td
    >>> from tidy3d.plugins.autograd.invdes import initialize_params_from_simulation
    >>> sim = td.Simulation(
    ...     size=(2.0, 2.0, 0.0),
    ...     grid_spec=td.GridSpec.uniform(dl=1.0),
    ...     boundary_spec=td.BoundarySpec.pml(x=True, y=True),
    ...     run_time=1e-12,
    ... )
    >>> box = td.Box(center=(0, 0, 0), size=(1.0, 1.0, 1.0))
    >>> params0 = np.zeros((3, 3))
    >>> def param_to_structure(p):
    ...     # Map params -> density in [0, 1], then to eps in [1, 4].
    ...     density = 0.5 * (1 + np.tanh(p))
    ...     eps = 1.0 + 3.0 * density
    ...     eps3d = eps.reshape((*p.shape, 1))
    ...     return td.Structure.from_permittivity_array(geometry=box, eps_data=eps3d)
    >>> params = initialize_params_from_simulation(
    ...     sim=sim,
    ...     param_to_structure=param_to_structure,
    ...     params0=params0,
    ...     maxiter=3,
    ... ) # doctest: +SKIP
    >>> params.shape # doctest: +SKIP
    (3, 3)
    """
    structure_init = param_to_structure(params0, **param_kwargs)

    if outside_handling not in ("extrapolate", "mask", "nan"):
        raise ValueError("'outside_handling' must be one of {'extrapolate', 'mask', 'nan'}.")

    # build base epsilon and interpolate onto design coords
    extend_flag = outside_handling != "nan"
    subgrid = sim.discretize(structure_init.geometry, extend=extend_flag)
    eps_base_da = sim.epsilon_on_grid(grid=subgrid, coord_key="centers", freq=freq)

    design_eps_da = structure_init.medium.permittivity
    design_coords = Coords(
        x=np.array(design_eps_da.coords["x"]),
        y=np.array(design_eps_da.coords["y"]),
        z=np.array(design_eps_da.coords["z"]),
    )
    _warn_if_geometry_center_misses_design_coords(
        coords=design_coords,
        bounds=structure_init.geometry.bounds,
    )

    if outside_handling == "nan":
        eps_base_interp = design_coords.spatial_interp(
            array=eps_base_da, interp_method="linear", fill_value=np.nan
        ).data
        mask = np.isfinite(eps_base_interp)
    else:
        eps_base_interp = design_coords.spatial_interp(
            array=eps_base_da, interp_method="linear", fill_value="extrapolate"
        ).data
        if outside_handling == "mask":
            # build mask from coverage bounds of base epsilon coordinates
            xb, yb, zb = (np.array(eps_base_da.coords[d]) for d in ("x", "y", "z"))
            xd, yd, zd = (np.array(design_eps_da.coords[d]) for d in ("x", "y", "z"))
            mask_x = (xd >= np.min(xb)) & (xd <= np.max(xb))
            mask_y = (yd >= np.min(yb)) & (yd <= np.max(yb))
            mask_z = (zd >= np.min(zb)) & (zd <= np.max(zb))
            mask = (mask_x[:, None, None]) & (mask_y[None, :, None]) & (mask_z[None, None, :])
        else:
            mask = None

    if mask is not None:
        covered = int(np.sum(mask))
        total = int(np.prod(mask.shape))
        frac = covered / max(total, 1)
        if frac < 0.9:
            log.warning(
                f"Only {frac:.1%} of design points are covered by base epsilon sampling. "
                "Consider adding a 'MeshOverrideStructure' or adjusting design coordinates."
            )

    if mask is None:
        denom = np.sqrt(np.sum(eps_base_interp.real**2 + eps_base_interp.imag**2))
    else:
        denom = np.sqrt(
            np.sum((eps_base_interp.real[mask]) ** 2 + (eps_base_interp.imag[mask]) ** 2)
        )
    denom = 1.0 if denom == 0 else denom

    def loss_fn(params_vec: np.ndarray) -> float:
        params = params_vec.reshape(params0.shape)
        structure = param_to_structure(params, **param_kwargs)
        eps_design = structure.medium.permittivity.data
        if mask is None:
            res = eps_base_interp - eps_design
            return 0.5 * np.sum(res.real**2 + res.imag**2) / denom
        res = (eps_base_interp - eps_design)[mask]
        return 0.5 * np.sum(res.real**2 + res.imag**2) / denom

    val_and_grad = value_and_grad(loss_fn)

    WINDOW = 3
    state = {
        "vals": deque(maxlen=WINDOW),
        "best_val": np.inf,
        "best_x": params0.ravel().copy(),
    }

    def callback(xk: np.ndarray) -> None:
        val = loss_fn(xk)
        if val < state["best_val"]:
            state["best_val"] = val
            state["best_x"] = xk.copy()
        state["vals"].append(val)
        if len(state["vals"]) == WINDOW:
            v_then = state["vals"][0]
            v_now = state["vals"][-1]
            rel_improve = (v_then - v_now) / max(abs(v_then), 1e-12)
            if rel_improve < rel_improve_tol:
                raise StopIteration

    bounds_list = [bounds] * params0.size
    try:
        if verbose:
            log.warning("SciPy's L-BFGS-B optimizer no longer supports verbose output. ")
        res = minimize(
            fun=val_and_grad,
            x0=params0.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_list,
            callback=callback,
            options={"maxiter": maxiter},
        )
        x_final = res.x
    except StopIteration:
        x_final = state["best_x"]
    return x_final.reshape(params0.shape)


def _warn_if_geometry_center_misses_design_coords(
    coords: Coords,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    """Warn when resolved design coordinates skip a finite geometry center."""

    lower, upper = bounds
    missed_axes = []
    for axis, axis_coords, lo, hi in zip("xyz", coords.to_list, lower, upper):
        if not np.isfinite(lo) or not np.isfinite(hi) or len(axis_coords) <= 1:
            continue

        center = 0.5 * (lo + hi)
        if np.any(np.isclose(axis_coords, center, rtol=rtol, atol=atol)):
            continue

        missed_axes.append(f"{axis}={center:.6g}")

    if missed_axes:
        log.warning(
            "Design coordinates do not include the geometry center "
            f"({', '.join(missed_axes)}). Centered features may appear half-cell shifted "
            "or kinked when combined with symmetry or projection constraints. "
            "If you need a design pixel centered on the geometry center, use an odd number "
            "of pixels along those axes."
        )
