"""Abstract and primitive geometry base classes."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import Field, NonNegativeFloat

from tidy3d.components.autograd import TracedCoordinate, TracedFloat
from tidy3d.components.types import (  # noqa: TC
    Axis,
    PlanePosition,
)
from tidy3d.constants import LARGE_NUMBER, MICROMETER, RADIAN

from .core import Geometry


class Centered(Geometry, ABC):
    """Geometry with a well defined center."""

    center: TracedCoordinate = Field(
        default=(0.0, 0.0, 0.0),
        title="Center",
        description="Center of object in x, y, and z.",
        json_schema_extra={"units": MICROMETER},
    )


class SimplePlaneIntersection(Geometry, ABC):
    """A geometry where intersections with an axis aligned plane may be computed efficiently."""


class Planar(SimplePlaneIntersection, Geometry, ABC):
    """Geometry with one ``axis`` that is slab-like with thickness ``height``."""

    axis: Axis = Field(
        default=2,
        title="Axis",
        description="Specifies dimension of the planar axis (0,1,2) -> (x,y,z).",
    )

    sidewall_angle: TracedFloat = Field(
        default=0.0,
        title="Sidewall angle",
        description="Angle of the sidewall. "
        "``sidewall_angle=0`` (default) specifies a vertical wall; "
        "``0<sidewall_angle<np.pi/2`` specifies a shrinking cross section "
        "along the ``axis`` direction; "
        "and ``-np.pi/2<sidewall_angle<0`` specifies an expanding cross section "
        "along the ``axis`` direction.",
        json_schema_extra={"units": RADIAN},
    )

    reference_plane: PlanePosition = Field(
        default="middle",
        title="Reference plane for cross section",
        description="The position of the plane where the supplied cross section are "
        "defined. The plane is perpendicular to the ``axis``. "
        "The plane is located at the ``bottom``, ``middle``, or ``top`` of the "
        "geometry with respect to the axis. "
        "E.g. if ``axis=1``, ``bottom`` refers to the negative side of the y-axis, and "
        "``top`` refers to the positive side of the y-axis.",
    )

    @property
    @abstractmethod
    def center_axis(self) -> float:
        """Gets the position of the center of the geometry in the out of plane dimension."""

    @property
    @abstractmethod
    def length_axis(self) -> float:
        """Gets the length of the geometry along the out of plane dimension."""

    @property
    def finite_length_axis(self) -> float:
        """Gets the length of the geometry along the out of plane dimension.
        If the length is td.inf, return ``LARGE_NUMBER``
        """
        return min(self.length_axis, LARGE_NUMBER)

    @property
    def reference_axis_pos(self) -> float:
        """Coordinate along the slab axis at the reference plane.

        Returns the axis coordinate corresponding to the selected
        reference_plane:
        - "bottom": lower bound of slab_bounds
        - "middle": center_axis
        - "top": upper bound of slab_bounds
        """
        if self.reference_plane == "bottom":
            return self.slab_bounds[0]
        if self.reference_plane == "top":
            return self.slab_bounds[1]
        # default to middle
        return self.center_axis


class Circular(Geometry):
    """Geometry with circular characteristics (specified by a radius)."""

    radius: NonNegativeFloat = Field(
        title="Radius",
        description="Radius of geometry.",
        json_schema_extra={"units": MICROMETER},
    )


"""Primitive classes"""
