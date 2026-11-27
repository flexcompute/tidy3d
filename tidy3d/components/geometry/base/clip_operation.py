"""Clip geometry operation."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from flexcompute.geometry.base import to_polygon_list
from pydantic import Field

from tidy3d.components.autograd.path_utils import resolve_delegated_autograd_route
from tidy3d.components.base import cached_property
from tidy3d.components.types import ClipOperationType
from tidy3d.components.types.base import discriminated_union
from tidy3d.exceptions import ValidationError

from .core import (
    _TRANSLATION_PATH,
    Geometry,
)

if TYPE_CHECKING:
    from typing import Self

    from tidy3d.components.autograd import AutogradFieldMap
    from tidy3d.components.autograd.derivative_terms import ShapeDerivativeContext
    from tidy3d.components.autograd.types import GeometryAdjointSettings, PathType
    from tidy3d.components.geometry.utils import GeometryType
    from tidy3d.components.types import Axis, Shapely
    from tidy3d.em.translate.sample_sets import SamplingContext, SurfaceSampleSet


class ClipOperation(Geometry):
    """Class representing the result of a set operation between geometries."""

    operation: ClipOperationType = Field(
        title="Operation Type",
        description="Operation to be performed between geometries.",
    )

    geometry_a: discriminated_union(GeometryType) = Field(
        title="Geometry A",
        description="First operand for the set operation. It can be any geometry type, including "
        ":class:`GeometryGroup`.",
    )

    geometry_b: discriminated_union(GeometryType) = Field(
        title="Geometry B",
        description="Second operand for the set operation. It can also be any geometry type.",
    )

    @staticmethod
    def to_polygon_list(base_geometry: Shapely, cleanup: bool = False) -> list[Shapely]:
        """Return a list of valid polygons from a shapely geometry, discarding points, lines, and
        empty polygons, and empty triangles within polygons.

        Parameters
        ----------
        base_geometry : shapely.geometry.base.BaseGeometry
            Base geometry for inspection.
        cleanup: bool = False
            If True, applies precision-grid cleanup and boundary simplification;
            features that collapse on the grid are discarded.
            This is useful for removing artifacts from 2D plots displayed to the user.

        Returns
        -------
        list[shapely.geometry.base.BaseGeometry]
            Valid polygons retrieved from ``base geometry``.
        """
        return to_polygon_list(base_geometry, cleanup=cleanup)

    @cached_property
    def _normal_2dmaterial(self) -> Axis:
        """Get the normal to the given geometry, checking that it is a 2D geometry."""
        normal_a = self.geometry_a._normal_2dmaterial
        normal_b = self.geometry_b._normal_2dmaterial

        if normal_a != normal_b:
            raise ValidationError(
                "'Medium2D' requires both geometries in the 'ClipOperation' to "
                "have exactly one dimension with zero size in common."
            )

        plane_position_a = self.geometry_a.bounds[0][normal_a]
        plane_position_b = self.geometry_b.bounds[0][normal_b]

        if plane_position_a != plane_position_b:
            raise ValidationError(
                "'Medium2D' requires both geometries in the 'ClipOperation' to be co-planar."
            )
        return normal_a

    def _update_from_bounds(self, bounds: tuple[float, float], axis: Axis) -> ClipOperation:
        """Returns an updated geometry which has been transformed to fit within ``bounds``
        along the ``axis`` direction."""
        new_geom_a = self.geometry_a._update_from_bounds(bounds=bounds, axis=axis)
        new_geom_b = self.geometry_b._update_from_bounds(bounds=bounds, axis=axis)
        return self.updated_copy(geometry_a=new_geom_a, geometry_b=new_geom_b)

    def _resolve_autograd_route(self, field_path: tuple[Any, ...]) -> None:
        """Resolve and validate one traced ClipOperation path for adjoint routing."""
        if field_path == _TRANSLATION_PATH:
            self.geometry_a._resolve_autograd_route(field_path)
            self.geometry_b._resolve_autograd_route(field_path)
            return
        return resolve_delegated_autograd_route(
            parameter_kind="geometry",
            owner_kind="geometry type",
            owner_name=type(self).__name__,
            field_path=field_path,
            delegates={"geometry_a": self.geometry_a, "geometry_b": self.geometry_b},
            supported_parameters=(
                "geometry_a.<parameter>",
                "geometry_b.<parameter>",
            ),
        )

    @staticmethod
    def _operand_paths(paths: list[PathType]) -> dict[str, list[PathType]]:
        """Group operand-relative sub-paths by operand key."""
        geometry_paths = {"geometry_a": [], "geometry_b": []}
        for path in paths:
            if path == _TRANSLATION_PATH:
                geometry_paths["geometry_a"].append(path)
                geometry_paths["geometry_b"].append(path)
                continue
            geometry_key, *sub_path = path
            geometry_paths[geometry_key].append(tuple(sub_path))
        return geometry_paths

    def _adjoint_sampling_geometry(self, settings: GeometryAdjointSettings) -> Self:
        """Use each operand's sampled boundary for Boolean containment."""
        updates = {
            name: getattr(self, name)._adjoint_sampling_geometry(settings)
            for name in ("geometry_a", "geometry_b")
        }
        if all(value is getattr(self, name) for name, value in updates.items()):
            return self
        return self.updated_copy(deep=False, validate=False, **updates)

    def _make_adjoint_sample_sets(
        self, paths: list[PathType], ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> dict[PathType, SurfaceSampleSet]:
        """Route generation to both operands, prefixing their canonical keys.

        Operands generate their full (unmasked) surfaces; the shape term masks the points
        the clip removes.
        """
        geometry_map = {
            "geometry_a": self.geometry_a,
            "geometry_b": self.geometry_b,
        }
        sample_sets = {}
        for geometry_key, operand_paths in self._operand_paths(paths).items():
            if not operand_paths:
                continue
            geometry = geometry_map[geometry_key]
            ctx_operand = ctx.updated_copy(
                bounds=geometry.bounds,
                bounds_intersect=self.bounds_intersection(geometry.bounds, ctx.simulation_bounds),
            )
            operand_sets = geometry._make_adjoint_sample_sets(
                paths=operand_paths, ctx=ctx_operand, settings=settings
            )
            for key, key_sample_sets in operand_sets.items():
                sample_sets[(geometry_key, *key)] = key_sample_sets
        return sample_sets

    def _compute_derivatives_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
    ) -> AutogradFieldMap:
        """Route consumption to both operands, accumulating their contributions."""
        geometry_map = {
            "geometry_a": self.geometry_a,
            "geometry_b": self.geometry_b,
        }
        grad_vjps = {}
        translation = np.zeros(3)
        requested_paths = set(paths)
        translation_requested = _TRANSLATION_PATH in requested_paths

        for geometry_key, operand_paths in self._operand_paths(paths).items():
            if not operand_paths:
                continue
            geometry = geometry_map[geometry_key]

            prefix = (geometry_key,)
            operand_sets = {
                key[1:]: value for key, value in sample_sets.items() if key[:1] == prefix
            }

            geometry_info = replace(
                derivative_info,
                # point forces are keyed like sample sets: strip the routing prefix so
                # the operand's local canonical keys resolve
                point_forces={
                    key[1:]: value
                    for key, value in derivative_info.point_forces.items()
                    if key[:1] == prefix
                },
                point_force_moments={
                    key[1:]: value
                    for key, value in derivative_info.point_force_moments.items()
                    if key[:1] == prefix
                },
            )

            vjp_dict_geometry = geometry._compute_derivatives_from_sample_sets(
                sample_sets=operand_sets,
                paths=operand_paths,
                derivative_info=geometry_info,
            )

            for geo_path, geo_vjp in vjp_dict_geometry.items():
                path = (geometry_key, *geo_path)
                if geo_path == _TRANSLATION_PATH and translation_requested:
                    translation += geo_vjp
                    if path not in requested_paths:
                        continue
                grad_vjps[path] = geo_vjp

        if translation_requested:
            grad_vjps[_TRANSLATION_PATH] = tuple(translation.tolist())
        return grad_vjps
