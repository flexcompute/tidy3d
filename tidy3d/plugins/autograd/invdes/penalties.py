from __future__ import annotations

from typing import TYPE_CHECKING

import autograd.numpy as np
from flexcompute.em.numerical.raw import curvature as curvature_numerics
from flexcompute.em.numerical.raw import length_scale as length_scale_numerics
from flexcompute.em.numerical.raw.spatial import active_spacing, squeezed_kernel_size
from pydantic import Field, NonNegativeFloat, PositiveFloat

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.plugins.autograd.types import PaddingType

from .filters import _get_kernel_size
from .parametrizations import FilterAndProject
from .symmetries import MirrorSymmetry, expand_mirror_symmetry

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from tidy3d.components.types import ArrayFloat2D

    from .parametrizations import FilterAndProjectResult


class ErosionDilationPenalty(Tidy3dBaseModel):
    """A class that computes a penalty for erosion/dilation of a parameter map not being unity."""

    radius: float | tuple[float, ...] = Field(
        title="Radius",
        description="The radius of the kernel.",
    )
    dl: float | tuple[float, ...] = Field(
        title="Grid Spacing",
        description="The grid spacing.",
    )
    size_px: int | tuple[int, ...] | None = Field(
        default=None,
        title="Size in Pixels",
        description="The size of the kernel in pixels.",
    )
    beta: NonNegativeFloat = Field(
        default=20.0,
        title="Beta",
        description="The beta parameter for the tanh projection.",
    )
    eta: NonNegativeFloat = Field(
        default=0.5,
        title="Eta",
        description="The eta parameter for the tanh projection.",
    )
    filter_type: str = Field(
        default="conic",
        title="Filter Type",
        description="The type of filter to create.",
    )
    padding: PaddingType = Field(
        default="reflect",
        title="Padding",
        description="The padding mode to use.",
    )
    symmetry: MirrorSymmetry | None = Field(
        default=None,
        title="Mirror Symmetry",
        description="Optional per-axis mirror symmetry applied by expanding the array across "
        "selected low or high boundaries before evaluating the penalty.",
    )
    delta_eta: float = Field(
        default=0.01,
        title="Delta Eta",
        description="The binarization threshold for erosion and dilation operations.",
    )

    def __call__(self, array: NDArray) -> float:
        """Compute the erosion/dilation penalty for a given array.

        Parameters
        ----------
        array : np.ndarray
            The input array to compute the penalty for.

        Returns
        -------
        float
            The computed erosion/dilation penalty.
        """
        working_array = array
        if self.symmetry is not None:
            working_array, _ = expand_mirror_symmetry(array, symmetry=self.symmetry)

        filtproj = FilterAndProject(
            radius=self.radius,
            dl=self.dl,
            size_px=self.size_px,
            beta=self.beta,
            eta=self.eta,
            filter_type=self.filter_type,
            padding=self.padding,
        )

        eta_dilate = 0.0 + self.delta_eta
        eta_eroded = 1.0 - self.delta_eta

        def _dilate(arr: NDArray) -> NDArray:
            return filtproj(arr, eta=eta_dilate)

        def _erode(arr: NDArray) -> NDArray:
            return filtproj(arr, eta=eta_eroded)

        def _open(arr: NDArray) -> NDArray:
            return _dilate(_erode(arr))

        def _close(arr: NDArray) -> NDArray:
            return _erode(_dilate(arr))

        diff = _close(working_array) - _open(working_array)

        if not np.any(diff):
            return 0.0

        return np.linalg.norm(diff) / np.sqrt(diff.size)


def make_erosion_dilation_penalty(
    radius: float | tuple[float, ...],
    dl: float | tuple[float, ...],
    *,
    size_px: int | tuple[int, ...] | None = None,
    beta: float = 20.0,
    eta: float = 0.5,
    delta_eta: float = 0.01,
    padding: PaddingType = "reflect",
    symmetry: MirrorSymmetry | None = None,
) -> Callable:
    """Computes a penalty for erosion/dilation of a parameter map not being unity.

    See Also
    --------
    :func:`~penalties.ErosionDilationPenalty`.
    """
    return ErosionDilationPenalty(
        radius=radius,
        dl=dl,
        size_px=size_px,
        beta=beta,
        eta=eta,
        delta_eta=delta_eta,
        padding=padding,
        symmetry=symmetry,
    )


class LengthScaleConstraint(Tidy3dBaseModel):
    """Geometric minimum length-scale constraints for a conic-filtered, projected density.

    Implements the solid and void constraints of Zhou et al. [1]_ with the settings of
    Arrieta et al. [2]_. With filtered field :math:`\\tilde\\rho`, projected field
    :math:`\\hat\\rho` and filter radius :math:`R`:

    .. math::

        g_s = \\operatorname{mean}\\left[\\hat\\rho\\, e^{-c |\\nabla\\tilde\\rho|^2}
        \\min(\\tilde\\rho - \\eta_e, 0)^2\\right], \\quad
        g_v = \\operatorname{mean}\\left[(1 - \\hat\\rho)\\, e^{-c |\\nabla\\tilde\\rho|^2}
        \\min(\\eta_d - \\tilde\\rho, 0)^2\\right],

    with :math:`c = 64 R^2` and :math:`\\eta_d = 1 - \\eta_e`. The constraint takes the result
    of :meth:`.FilterAndProject.evaluate`, so it measures the fields of the design being
    simulated, with the filter, projection, ``beta`` and ``eta`` that produced it. The filter
    must be conic and the effective ``eta`` 0.5.

    .. code-block:: python

        project = FilterAndProject(radius=0.1, dl=0.02, beta=np.inf, projection="ssp2")
        width = LengthScaleConstraint(min_length_scale=0.1)

        result = project.evaluate(params)
        density = result.design
        g_s, g_v = width(result)

    The thresholds differ from the published ones. Those assume a 1D hat kernel; the conic
    filter here is a 2D radial cone, and :math:`\\eta_e` is derived for it with the same
    construction (for :math:`\\ell = R`, 0.78 instead of 0.75). :math:`R` is the radius the
    sampled kernel actually has, ``ceil(radius / dl) * dl`` or ``(size_px - 1) / 2`` pixels.
    Arrieta et al. recommend ``radius = min_length_scale``; the thresholds require
    ``min_length_scale <= 1.5 * R``, the range Arrieta et al. validate, and a kernel radius of at
    least 3 pixels.

    Switch the constraints on in the final :math:`\\beta = \\infty` stage. Without a
    constrained optimizer, add them to the objective as penalty terms.

    .. warning::
        Experimental: the API and defaults may change in a future release.

    Notes
    -----
    .. [1] M. Zhou, B. S. Lazarov, F. Wang, O. Sigmund, "Minimum length scale in topology
       optimization by geometric constraints", Comput. Methods Appl. Mech. Eng. 293 (2015).
    .. [2] R. Arrieta et al., "Hyperparameter-free minimum-lengthscale constraints for
       topology optimization", arXiv:2507.16108 (2025).
    """

    min_length_scale: PositiveFloat = Field(
        title="Minimum Length Scale",
        description="Target minimum width of solid and void features, in the units of the "
        "filter's 'dl', or in pixels when it has none.",
    )
    tolerance: PositiveFloat = Field(
        default=1e-8,
        title="Tolerance",
        description="Constraint tolerance epsilon used by the normalized form.",
    )
    normalized: bool = Field(
        default=False,
        title="Normalized",
        description="Return 'g / tolerance - 1', which is satisfied when non-positive, instead "
        "of the raw 'g'.",
    )

    def __call__(self, result: FilterAndProjectResult) -> tuple[float, float]:
        """Return the solid and void constraint values ``(g_s, g_v)`` of a projected design.

        Parameters
        ----------
        result : :class:`.FilterAndProjectResult`
            The output of :meth:`.FilterAndProject.evaluate` for the design being constrained.

        Returns
        -------
        tuple[float, float]
            The solid and void constraint values.
        """
        filter_and_project = result.parametrization
        if filter_and_project.filter_type != "conic":
            raise ValueError(
                "Length-scale constraints require a conic filter; the thresholds are derived "
                "for it."
            )
        # The eroded and dilated thresholds are symmetric about the 0.5 midpoint.
        if result.eta != 0.5:
            raise ValueError(
                "Length-scale constraints require a projection midpoint 'eta' of 0.5; evaluate "
                "the nominal design."
            )
        spacing = active_spacing(filter_and_project.dl, result.filtered.shape)
        if not np.all(np.isfinite(spacing) & (spacing > 0)):
            raise ValueError("Length-scale constraints require finite, positive grid spacing.")
        if not np.allclose(spacing, spacing[0], rtol=1e-12, atol=0):
            raise ValueError(
                "Length-scale constraints require equal grid spacing along the non-singleton axes."
            )
        kernel_size = _get_kernel_size(
            filter_and_project.radius, filter_and_project.dl, filter_and_project.size_px
        )
        kernel_size = set(squeezed_kernel_size(kernel_size, result.filtered.shape))
        if len(kernel_size) != 1:
            raise ValueError(
                "Length-scale constraints require a round conic kernel, the same size along the "
                "non-singleton axes; pass size_px if rounding in dl changes the size per axis."
            )
        radius = (kernel_size.pop() - 1) / 2
        if radius < length_scale_numerics.MIN_KERNEL_RADIUS_PX:
            raise ValueError(
                "Length-scale constraints need a conic kernel radius of at least "
                f"{length_scale_numerics.MIN_KERNEL_RADIUS_PX} pixels; a coarser sampled cone "
                "departs from the thresholds."
            )
        length_scale = self.min_length_scale / spacing[0]
        if length_scale > length_scale_numerics.MAX_LENGTH_SCALE_RATIO * radius:
            raise ValueError(
                "'min_length_scale' must not exceed 1.5 times the filter radius; beyond that "
                "the constraints reject features wider than the target. Increase the radius."
            )

        solid, void = length_scale_numerics.length_scale_violations(
            np.squeeze(result.filtered),
            np.squeeze(result.projected),
            radius=radius,
            length_scale=length_scale,
            periodic=filter_and_project.padding == "wrap",
        )
        g_s = np.mean(np.reshape(solid, result.filtered.shape)[result.crop_slices])
        g_v = np.mean(np.reshape(void, result.filtered.shape)[result.crop_slices])
        if self.normalized:
            return g_s / self.tolerance - 1, g_v / self.tolerance - 1
        return g_s, g_v


def make_length_scale_constraint(
    min_length_scale: float, *, tolerance: float = 1e-8, normalized: bool = False
) -> Callable:
    """Create a function returning the solid and void minimum length-scale constraints.

    See Also
    --------
    :func:`~penalties.LengthScaleConstraint`.
    """
    return LengthScaleConstraint(
        min_length_scale=min_length_scale, tolerance=tolerance, normalized=normalized
    )


def curvature(dp: NDArray, ddp: NDArray) -> NDArray:
    """Calculate the curvature at a point given the first and second derivatives.

    Parameters
    ----------
    dp : np.ndarray
        The first derivative at the point, with (x, y) entries in the first dimension.
    ddp : np.ndarray
        The second derivative at the point, with (x, y) entries in the first dimension.

    Returns
    -------
    np.ndarray
        The curvature at the given point.

    Notes
    -----
    The curvature can be positive or negative, indicating the direction of curvature.
    The radius of curvature is defined as 1 / |κ|, where κ is the curvature.
    """
    return curvature_numerics.curvature(dp, ddp)


def bezier_with_grads(
    t: float, p0: NDArray, pc: NDArray, p2: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Compute the Bezier curve and its first and second derivatives at a given point.

    Parameters
    ----------
    t : float
        The parameter at which to evaluate the Bezier curve.
    p0 : np.ndarray
        The first control point of the Bezier curve.
    pc : np.ndarray
        The central control point of the Bezier curve.
    p2 : np.ndarray
        The last control point of the Bezier curve.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        A tuple containing the Bezier curve value, its first derivative, and its second derivative at the given point.
    """
    return curvature_numerics.bezier_with_grads(t, p0, pc, p2)


def bezier_curvature(x: NDArray, y: NDArray, t: NDArray | float = 0.5) -> NDArray:
    """
    Calculate the curvature of a Bezier curve at a given parameter t.

    Parameters
    ----------
    x : np.ndarray
        The x-coordinates of the control points.
    y : np.ndarray
        The y-coordinates of the control points.
    t : Union[np.ndarray, float] = 0.5
        The parameter at which to evaluate the curvature.

    Returns
    -------
    np.ndarray
        The curvature of the Bezier curve at the given parameter t.
    """
    return curvature_numerics.bezier_curvature(x, y, t)


def make_curvature_penalty(
    min_radius: float, alpha: float = 1.0, kappa: float = 10.0, *, eps: float = 1e-6
) -> Callable:
    """Create a penalty function based on the curvature of a set of points.

    Parameters
    ----------
    min_radius : float
        The minimum radius of curvature.
    alpha : float = 1.0
        Scaling factor for the penalty.
    kappa : float = 10.0
        Exponential factor for the penalty.
    eps : float = 1e-6
        A small value to avoid division by zero.

    Returns
    -------
    Callable
        A function that computes the curvature penalty for a given set of points.

    Notes
    -----
    The penalty function is defined as:

    .. math::

        p(r) = \\frac{\\mathrm{exp}(-\\kappa(r - r_{min}))}{1 + \\mathrm{exp}(-\\kappa(r - r_{min}))}

    This formula was described by A. Micheals et al.
    "Leveraging continuous material averaging for inverse electromagnetic design",
    Optics Express (2018).
    """

    def _curvature_penalty(points: ArrayFloat2D) -> float:
        return curvature_numerics.curvature_penalty(
            points, min_radius=min_radius, alpha=alpha, kappa=kappa, eps=eps
        )

    return _curvature_penalty
