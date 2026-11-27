"""Geometry group."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import Field

from tidy3d.components.autograd.path_utils import (
    raise_with_traced_path_context,
)
from tidy3d.components.base import cached_property
from tidy3d.components.types.base import discriminated_union
from tidy3d.exceptions import AdjointError, ValidationError

from .core import _TRANSLATION_PATH, Geometry, _raise_unsupported_traced_geometry_path

if TYPE_CHECKING:
    from typing import Self

    from tidy3d.components.autograd import AutogradFieldMap
    from tidy3d.components.autograd.derivative_terms import ShapeDerivativeContext
    from tidy3d.components.autograd.types import GeometryAdjointSettings, PathType
    from tidy3d.components.geometry.utils import GeometryType
    from tidy3d.components.types import Axis
    from tidy3d.em.translate.sample_sets import SamplingContext, SurfaceSampleSet


class GeometryGroup(Geometry):
    """A collection of Geometry objects that can be called as a single geometry object."""

    geometries: tuple[discriminated_union(GeometryType), ...] = Field(
        min_length=1,
        title="Geometries",
        description="Tuple of geometries in a single grouping. "
        "Can provide significant performance enhancement in ``Structure`` when all geometries are "
        "assigned the same medium.",
    )

    @cached_property
    def _normal_2dmaterial(self) -> Axis:
        """Get the normal to the given geometry, checking that it is a 2D geometry."""

        normals = {geom._normal_2dmaterial for geom in self.geometries}

        if len(normals) != 1:
            raise ValidationError(
                "'Medium2D' requires all geometries in the 'GeometryGroup' to "
                "share exactly one dimension with zero size."
            )
        normal = list(normals)[0]
        positions = {geom.bounds[0][normal] for geom in self.geometries}
        if len(positions) != 1:
            raise ValidationError(
                "'Medium2D' requires all geometries in the 'GeometryGroup' to be co-planar."
            )
        return normal

    def _update_from_bounds(self, bounds: tuple[float, float], axis: Axis) -> GeometryGroup:
        """Returns an updated geometry which has been transformed to fit within ``bounds``
        along the ``axis`` direction."""
        new_geometries = tuple(
            geometry._update_from_bounds(bounds=bounds, axis=axis) for geometry in self.geometries
        )
        return self.updated_copy(geometries=new_geometries)

    def _resolve_autograd_route(self, field_path: tuple[Any, ...]) -> None:
        """Resolve and validate one traced GeometryGroup path for adjoint routing."""
        if field_path == _TRANSLATION_PATH:
            for geometry in self.geometries:
                geometry._resolve_autograd_route(field_path)
            return
        if len(field_path) < 2 or field_path[0] != "geometries":
            _raise_unsupported_traced_geometry_path(
                type(self).__name__,
                field_path,
                supported_parameters=("geometries[index].<parameter>",),
            )

        index = field_path[1]
        sub_path = field_path[2:]
        try:
            self.geometries[index]._resolve_autograd_route(sub_path)
        except AdjointError as err:
            raise_with_traced_path_context(
                err,
                parameter_kind="geometry",
                local_path=sub_path,
                full_path=field_path,
            )

    def _sub_paths_by_child(self, paths: list[PathType]) -> dict[int, list[PathType]]:
        """Group child-relative sub-paths by child geometry index."""
        grouped: dict[int, list[PathType]] = {}
        for field_path in paths:
            if field_path == _TRANSLATION_PATH:
                for index in range(len(self.geometries)):
                    grouped.setdefault(index, []).append(field_path)
                continue
            _, index, *geo_path = field_path
            grouped.setdefault(index, []).append(tuple(geo_path))
        return grouped

    def _adjoint_sampling_geometry(self, settings: GeometryAdjointSettings) -> Self:
        """Use each child's sampled boundary for Boolean containment."""
        children = tuple(child._adjoint_sampling_geometry(settings) for child in self.geometries)
        if all(a is b for a, b in zip(children, self.geometries)):
            return self
        return self.updated_copy(deep=False, validate=False, geometries=children)

    def _make_adjoint_sample_sets(
        self, paths: list[PathType], ctx: SamplingContext, settings: GeometryAdjointSettings
    ) -> dict[PathType, SurfaceSampleSet]:
        """Route generation to child geometries, prefixing their canonical keys.

        All of a child's requested paths are generated in one call so canonical sets
        shared across derivative paths (e.g. box faces) are produced exactly once.
        """
        sample_sets = {}
        for index, child_paths in self._sub_paths_by_child(paths).items():
            child = self.geometries[index]
            ctx_child = ctx.updated_copy(
                bounds=child.bounds,
                bounds_intersect=self.bounds_intersection(child.bounds, ctx.simulation_bounds),
            )
            child_sets = child._make_adjoint_sample_sets(
                paths=child_paths, ctx=ctx_child, settings=settings
            )
            for key, key_sample_sets in child_sets.items():
                sample_sets[("geometries", index, *key)] = key_sample_sets
        return sample_sets

    def _compute_derivatives_from_sample_sets(
        self,
        sample_sets: dict[PathType, SurfaceSampleSet],
        paths: list[PathType],
        derivative_info: ShapeDerivativeContext,
    ) -> AutogradFieldMap:
        """Route consumption to child geometries, mapping their vjps to full paths."""
        grad_vjps = {}
        translation = np.zeros(3)
        requested_paths = set(paths)
        translation_requested = _TRANSLATION_PATH in requested_paths
        paths_by_child = self._sub_paths_by_child(paths)
        sets_by_child = {index: {} for index in paths_by_child}
        forces_by_child = {index: {} for index in paths_by_child}
        moments_by_child = {index: {} for index in paths_by_child}
        for payload, partitions in (
            (sample_sets, sets_by_child),
            (derivative_info.point_forces, forces_by_child),
            (derivative_info.point_force_moments, moments_by_child),
        ):
            for key, value in payload.items():
                if key[:1] == ("geometries",) and key[1] in partitions:
                    partitions[key[1]][key[2:]] = value

        for index, child_paths in paths_by_child.items():
            child = self.geometries[index]
            child_info = replace(
                derivative_info,
                point_forces=forces_by_child[index],
                point_force_moments=moments_by_child[index],
            )
            child_vjps = child._compute_derivatives_from_sample_sets(
                sample_sets=sets_by_child[index], paths=child_paths, derivative_info=child_info
            )

            for geo_path, geo_vjp in child_vjps.items():
                path = ("geometries", index, *geo_path)
                if geo_path == _TRANSLATION_PATH and translation_requested:
                    translation += geo_vjp
                    if path not in requested_paths:
                        continue
                grad_vjps[path] = geo_vjp

        if translation_requested:
            grad_vjps[_TRANSLATION_PATH] = tuple(translation.tolist())
        return grad_vjps
