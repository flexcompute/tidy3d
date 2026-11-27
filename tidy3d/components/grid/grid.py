"""Defines the FDTD grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from flexcompute.em.numerical.raw import grid as grid_numerics
from flexcompute.em.numerical.raw.spatial import (
    cell_sizes as _compute_1d_cell_sizes,
)
from pydantic import Field

from tidy3d.components.base import Tidy3dBaseModel, cached_property
from tidy3d.components.data.data_array import DataArray, ScalarFieldDataArray, SpatialDataArray
from tidy3d.components.data.utils import UnstructuredGridDataset
from tidy3d.components.types import ArrayFloat1D
from tidy3d.em.translate.grid import core_schema
from tidy3d.exceptions import SetupError

if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray

    from tidy3d.compat import Self
    from tidy3d.components.data.utils import UnstructuredGridDatasetType
    from tidy3d.components.geometry.base import Box, Geometry
    from tidy3d.components.types import ArrayLike, Axis, Coordinate, InterpMethod

# data type of one dimensional coordinate array.
Coords1D = ArrayFloat1D

# Percentage tolerance for identifying minimal cell sizes
MIN_CELL_SIZE_TOLERANCE = 0.05  # 5%

# Maximum number of minimal cell size locations to return
MAX_MIN_SIZE_LOCATIONS = 10


class Coords(Tidy3dBaseModel):
    """Holds data about a set of x,y,z positions on a grid.

    Example
    -------
    >>> x = np.linspace(-1, 1, 10)
    >>> y = np.linspace(-1, 1, 11)
    >>> z = np.linspace(-1, 1, 12)
    >>> coords = Coords(x=x, y=y, z=z)
    """

    x: Coords1D = Field(
        title="X Coordinates",
        description="1-dimensional array of x coordinates.",
    )

    y: Coords1D = Field(
        title="Y Coordinates",
        description="1-dimensional array of y coordinates.",
    )

    z: Coords1D = Field(
        title="Z Coordinates",
        description="1-dimensional array of z coordinates.",
    )

    @property
    def to_dict(self) -> dict[str, Any]:
        """Return a dict of the three Coord1D objects as numpy arrays."""
        return {key: self.model_dump()[key] for key in "xyz"}

    @property
    def to_list(self) -> list[NDArray]:
        """Return a list of the three Coord1D objects as numpy arrays."""
        return list(self.to_dict.values())

    @cached_property
    def cell_sizes(self) -> SpatialDataArray:
        """Returns the sizes of the cells in each coordinate array as a dictionary."""
        cell_sizes = {}

        coord_dict = self.to_dict
        for dim in "xyz":
            if len(coord_dict[dim]) <= 1:
                cell_sizes[dim] = 1
            else:
                cell_sizes[dim] = _compute_1d_cell_sizes(np.asarray(coord_dict[dim]))

        return cell_sizes

    @cached_property
    def cell_size_meshgrid(self) -> NDArray:
        """Returns an N-dimensional grid where N is the number of coordinate arrays that have more than one
        element. Each grid element corresponds to the size of the mesh cell in N-dimensions and 1 for N=0."""
        coord_dict = self.to_dict

        cell_size_meshgrid = np.squeeze(np.ones(tuple(len(coord_dict[dim]) for dim in "xyz")))
        meshgrid_elements = [
            size for dim, size in self.cell_sizes.items() if len(coord_dict[dim]) > 1
        ]

        if len(meshgrid_elements) > 1:
            meshgrid = np.meshgrid(*meshgrid_elements, indexing="ij")
            for idx in range(len(meshgrid)):
                cell_size_meshgrid *= np.reshape(meshgrid[idx], cell_size_meshgrid.shape)
        elif len(meshgrid_elements) == 1:
            cell_size_meshgrid = meshgrid_elements[0]

        return cell_size_meshgrid

    def _interp_from_xarray(
        self,
        array: SpatialDataArray | ScalarFieldDataArray,
        interp_method: InterpMethod,
        fill_value: Literal["extrapolate"] | float = "extrapolate",
    ) -> SpatialDataArray | ScalarFieldDataArray:
        """
        Similar to ``xarrray.DataArray.interp`` with 2 enhancements:

            1) Check if the coordinate of the supplied data are in monotonically increasing order.
            If they are, apply the faster ``assume_sorted=True``.

            2) For axes of single entry, instead of error, apply ``isel()`` along the axis.

        Parameters
        ----------
        array : Union[:class:`.SpatialDataArray`, :class:`.ScalarFieldDataArray`]
            Supplied scalar dataset
        interp_method : :class:`.InterpMethod`
            Interpolation method.
        fill_value : Union[Literal['extrapolate'], float] = "extrapolate"
            Value used to fill in for points outside the data range. If set to 'extrapolate',
            values will be extrapolated into those regions using the "nearest" method.

        Returns
        -------
        Union[:class:`.SpatialDataArray`, :class:`.ScalarFieldDataArray`]
            The interpolated spatial dataset.

        Note
        ----
        This method is called from a :class:`Coords` instance with the array to be interpolated as
        an argument, not the other way around.
        """
        # Check which axes need interpolation or selection
        interp_ax = []
        isel_ax = []
        for ax in "xyz":
            if array.sizes[ax] == 1:
                isel_ax.append(ax)
            else:
                interp_ax.append(ax)

        # apply iselection for the axis containing single entry
        if len(isel_ax) > 0:
            array = array.isel({ax: [0] * len(self.to_dict[ax]) for ax in isel_ax})
            array = array.assign_coords({ax: self.to_dict[ax] for ax in isel_ax})
            if len(interp_ax) == 0:
                return array

        # Apply interp for the rest
        is_sorted = all(np.all(np.diff(array.coords[f]) > 0) for f in interp_ax)
        interp_param = {
            "method": interp_method,
            "assume_sorted": is_sorted,
            "kwargs": {
                "bounds_error": False,
                "fill_value": fill_value,
            },
        }

        # Mark extrapolated points with nan's to fill in later
        if fill_value == "extrapolate" and interp_method != "nearest":
            interp_param["kwargs"]["fill_value"] = np.nan

        # interpolation
        interp_array = array.interp({ax: self.to_dict[ax] for ax in interp_ax}, **interp_param)

        # Fill in nan's with nearest values
        if fill_value == "extrapolate" and interp_method != "nearest":
            interp_param["method"] = "nearest"
            interp_param["kwargs"]["fill_value"] = "extrapolate"
            nearest_array = array.interp({ax: self.to_dict[ax] for ax in interp_ax}, **interp_param)
            interp_array.values[:] = np.where(
                np.isnan(interp_array.values), nearest_array.values, interp_array.values
            )

        return interp_array

    def _interp_from_unstructured(
        self,
        array: UnstructuredGridDatasetType,
        interp_method: InterpMethod,
        fill_value: Literal["extrapolate"] | float = "extrapolate",
    ) -> SpatialDataArray:
        """
        Interpolate from untructured grid onto a Cartesian one.

        Parameters
        ----------
        array : Union[class:`.TriangularGridDataset`, class:`.TetrahedralGridDataset`]
            Supplied scalar dataset
        interp_method : :class:`.InterpMethod`
            Interpolation method.
        fill_value : Union[Literal['extrapolate'], float] = "extrapolate"
            Value used to fill in for points outside the data range. If set to 'extrapolate',
            values will be extrapolated into those regions using the "nearest" method.

        Returns
        -------
        :class:`.SpatialDataArray`
            The interpolated spatial dataset.

        Note
        ----
        This method is called from a :class:`Coords` instance with the array to be interpolated as
        an argument, not the other way around.
        """
        interp_array = array.interp(
            **{ax: self.to_dict[ax] for ax in "xyz"}, method=interp_method, fill_value=fill_value
        )

        return interp_array

    def get_bounding_indices(
        self, coordinate: Coordinate, side: Literal["left", "right"], buffer: int = 0
    ) -> tuple[int, int, int]:
        """Find the bounding indices up to a buffer corresponding to the supplied coordinate. For x, y, z
        values supplied in coordinate, look for index into the x, y, and z coordinate arrays such that the
        value at that index bounds the supplied coordinate entry on either the 'right' or 'left' side specified by
        the side parameter. An optional buffer of number of indices can be specified with the default 0. All indices
        are bound by 0 and the length of each coordinate array so that they can be directly used to index into the
        coordinate arrays without going out of bounds."""

        if not ((side == "left") or (side == "right")):
            raise ValueError(f"Side should be 'left' or 'right', but got side={side}.")

        coords = self.to_dict
        coord_indices = []
        for idx, key in enumerate("xyz"):
            coords_for_axis = coords[key]
            index = np.searchsorted(coords_for_axis, coordinate[idx], side=side)

            if side == "left":
                index -= 1 + buffer
            else:
                index += buffer

            coord_indices.append(np.clip(index, 0, len(coords_for_axis) - 1))

        return tuple(coord_indices)

    def get_bounding_values(
        self, coordinate: Coordinate, side: Literal["left", "right"], buffer: int = 0
    ) -> Coordinate:
        """Find the bounding values corresponding to the supplied coordinate. The bounding values extract the values
        out of the coordinate arrays for the indices found in `get_bounding_indices`."""

        bounding_indices = self.get_bounding_indices(coordinate, side, buffer)

        coords = self.to_dict
        return tuple(coords[key][bounding_indices[idx]] for idx, key in enumerate("xyz"))

    def spatial_interp(
        self,
        array: SpatialDataArray | ScalarFieldDataArray | UnstructuredGridDatasetType,
        interp_method: InterpMethod,
        fill_value: Literal["extrapolate"] | float = "extrapolate",
    ) -> SpatialDataArray | ScalarFieldDataArray:
        """
        Similar to ``xarrray.DataArray.interp`` with 2 enhancements:

            1) (if input data is an ``xarrray.DataArray``) Check if the coordinate of the supplied
            data are in monotonically increasing order. If they are, apply the faster
            ``assume_sorted=True``.

            2) Data is assumed invariant along zero-size dimensions (if any).

        Parameters
        ----------
        array : Union[
                :class:`.SpatialDataArray`,
                :class:`.ScalarFieldDataArray`,
                :class:`.TriangularGridDataset`,
                :class:`.TetrahedralGridDataset`,
        ]
            Supplied scalar dataset
        interp_method : :class:`.InterpMethod`
            Interpolation method.
        fill_value : Union[Literal['extrapolate'], float] = "extrapolate"
            Value used to fill in for points outside the data range. If set to 'extrapolate',
            values will be extrapolated into those regions using the "nearest" method.

        Returns
        -------
        Union[:class:`.SpatialDataArray`, :class:`.ScalarFieldDataArray`]
            The interpolated spatial dataset.

        Note
        ----
        This method is called from a :class:`Coords` instance with the array to be interpolated as
        an argument, not the other way around.
        """

        # Check for empty dimensions
        result_coords = dict(self.to_dict)
        if any(len(v) == 0 for v in result_coords.values()):
            if isinstance(array, (SpatialDataArray, ScalarFieldDataArray)):
                for c in array.coords:
                    if c not in result_coords:
                        result_coords[c] = array.coords[c].values
            result_shape = tuple(len(v) for v in result_coords.values())
            result = DataArray(np.empty(result_shape, dtype=array.dtype), coords=result_coords)
            return result

        # interpolation
        if isinstance(array, UnstructuredGridDataset):
            return self._interp_from_unstructured(
                array=array, interp_method=interp_method, fill_value=fill_value
            )
        return self._interp_from_xarray(
            array=array, interp_method=interp_method, fill_value=fill_value
        )


class FieldGrid(Tidy3dBaseModel):
    """Holds the grid data for a single field.

    Example
    -------
    >>> x = np.linspace(-1, 1, 10)
    >>> y = np.linspace(-1, 1, 11)
    >>> z = np.linspace(-1, 1, 12)
    >>> coords = Coords(x=x, y=y, z=z)
    >>> field_grid = FieldGrid(x=coords, y=coords, z=coords)
    """

    x: Coords = Field(
        title="X Positions",
        description="x,y,z coordinates of the locations of the x-component of a vector field.",
    )

    y: Coords = Field(
        title="Y Positions",
        description="x,y,z coordinates of the locations of the y-component of a vector field.",
    )

    z: Coords = Field(
        title="Z Positions",
        description="x,y,z coordinates of the locations of the z-component of a vector field.",
    )


class YeeGrid(Tidy3dBaseModel):
    """Holds the yee grid coordinates for each of the E and H positions.

    Example
    -------
    >>> x = np.linspace(-1, 1, 10)
    >>> y = np.linspace(-1, 1, 11)
    >>> z = np.linspace(-1, 1, 12)
    >>> coords = Coords(x=x, y=y, z=z)
    >>> field_grid = FieldGrid(x=coords, y=coords, z=coords)
    >>> yee_grid = YeeGrid(E=field_grid, H=field_grid)
    >>> Ex_coords = yee_grid.E.x
    """

    E: FieldGrid = Field(
        title="Electric Field Grid",
        description="Coordinates of the locations of all three components of the electric field.",
    )

    H: FieldGrid = Field(
        title="Electric Field Grid",
        description="Coordinates of the locations of all three components of the magnetic field.",
    )

    @property
    def grid_dict(self) -> dict[str, Coords]:
        """The Yee grid coordinates associated to various field components as a dictionary."""
        return {
            "Ex": self.E.x,
            "Ey": self.E.y,
            "Ez": self.E.z,
            "Hx": self.H.x,
            "Hy": self.H.y,
            "Hz": self.H.z,
        }


class Grid(Tidy3dBaseModel):
    """Contains all information about the spatial positions of the FDTD grid.

    Example
    -------
    >>> x = np.linspace(-1, 1, 10)
    >>> y = np.linspace(-1, 1, 11)
    >>> z = np.linspace(-1, 1, 12)
    >>> coords = Coords(x=x, y=y, z=z)
    >>> grid = Grid(boundaries=coords)
    >>> centers = grid.centers
    >>> sizes = grid.sizes
    >>> yee_grid = grid.yee
    """

    _core_schema = core_schema

    boundaries: Coords = Field(
        title="Boundary Coordinates",
        description="x,y,z coordinates of the boundaries between cells, defining the FDTD grid.",
    )

    @staticmethod
    def _avg(coords1d: Coords1D) -> Coords1D:
        """Return average positions of an array of 1D coordinates."""
        return (coords1d[1:] + coords1d[:-1]) / 2.0

    @staticmethod
    def _min(coords1d: Coords1D) -> Coords1D:
        """Return minus positions of 1D coordinates."""
        return coords1d[:-1]

    @property
    def centers(self) -> Coords:
        """Return centers of the cells in the :class:`Grid`.

        Returns
        -------
        :class:`Coords`
            centers of the FDTD cells in x,y,z stored as :class:`Coords` object.

        Example
        -------
        >>> x = np.linspace(-1, 1, 10)
        >>> y = np.linspace(-1, 1, 11)
        >>> z = np.linspace(-1, 1, 12)
        >>> coords = Coords(x=x, y=y, z=z)
        >>> grid = Grid(boundaries=coords)
        >>> centers = grid.centers
        """
        return Coords(**{key: self._avg(val) for key, val in self.boundaries.to_dict.items()})

    @property
    def sizes(self) -> Coords:
        """Return sizes of the cells in the :class:`Grid`.

        Returns
        -------
        :class:`Coords`
            Sizes of the FDTD cells in x,y,z stored as :class:`Coords` object.

        Example
        -------
        >>> x = np.linspace(-1, 1, 10)
        >>> y = np.linspace(-1, 1, 11)
        >>> z = np.linspace(-1, 1, 12)
        >>> coords = Coords(x=x, y=y, z=z)
        >>> grid = Grid(boundaries=coords)
        >>> sizes = grid.sizes
        """
        return Coords(**{key: np.diff(val) for key, val in self.boundaries.to_dict.items()})

    @property
    def num_cells(self) -> tuple[int, int, int]:
        """Return sizes of the cells in the :class:`Grid`.

        Returns
        -------
        tuple[int, int, int]
            Number of cells in the grid in the x, y, z direction.

        Example
        -------
        >>> x = np.linspace(-1, 1, 10)
        >>> y = np.linspace(-1, 1, 11)
        >>> z = np.linspace(-1, 1, 12)
        >>> coords = Coords(x=x, y=y, z=z)
        >>> grid = Grid(boundaries=coords)
        >>> Nx, Ny, Nz = grid.num_cells
        """
        return [len(self.boundaries.model_dump()[dim]) - 1 for dim in "xyz"]

    @property
    def min_size(self) -> float:
        """Return minimal cells size in all dimensions.

        Returns
        -------
        float
            Minimal cells size in all dimensions.
        """
        return float(min(min(sizes) for sizes in self.sizes.to_list))

    @property
    def fine_mesh_info(self) -> dict[tuple[str, float], float]:
        """Return locations where cell sizes are minimal or near-minimal.

        Finds all grid cell centers where the cell size is within
        ``MIN_CELL_SIZE_TOLERANCE`` of the minimum cell size across all dimensions.
        Skips dimensions where cell sizes are nearly uniform (variation within
        ``MIN_CELL_SIZE_TOLERANCE``). Returns at most ``MAX_MIN_SIZE_LOCATIONS``
        entries.

        Returns
        -------
        dict[tuple[str, float], float]
            Dictionary mapping (dimension, location) tuples to cell sizes. Keys are
            tuples of (dimension, coordinate) where dimension is 'x', 'y', or 'z' and
            coordinate is the cell center position. Values are the corresponding cell
            sizes at those locations. Empty dict if all dimensions are nearly uniform.

        Example
        -------
        >>> x = np.array([0, 0.01, 0.02, 0.1, 0.2])  # varying cell sizes
        >>> y = np.linspace(-1, 1, 11)
        >>> z = np.linspace(-1, 1, 12)
        >>> coords = Coords(x=x, y=y, z=z)
        >>> grid = Grid(boundaries=coords)
        >>> min_locs = grid.fine_mesh_info
        >>> # Returns dict like {('x', 0.005): 0.01, ('x', 0.015): 0.01, ...}
        """
        min_cell_size = self.min_size
        threshold = min_cell_size * (1.0 + MIN_CELL_SIZE_TOLERANCE)

        centers = self.centers
        sizes = self.sizes

        locations = {}
        for dim in "xyz":
            dim_sizes = sizes.to_dict[dim]
            dim_centers = centers.to_dict[dim]

            # Skip nearly uniform dimensions
            min_dim_size = np.min(dim_sizes)
            max_dim_size = np.max(dim_sizes)
            if max_dim_size - min_dim_size <= MIN_CELL_SIZE_TOLERANCE * min_dim_size:
                continue

            # Find indices where cell size is within tolerance of minimum
            mask = dim_sizes <= threshold
            if np.any(mask):
                min_centers = dim_centers[mask]
                min_sizes = dim_sizes[mask]
                # Add each location and its size to the dictionary
                for center, size in zip(min_centers, min_sizes):
                    locations[(dim, float(center))] = float(size)
                    # Stop if we've reached the maximum number of locations
                    if len(locations) >= MAX_MIN_SIZE_LOCATIONS:
                        return locations

        return locations

    @property
    def max_size(self) -> float:
        """Return maximal cells size in all dimensions.

        Returns
        -------
        float
            Maximal cells size in all dimensions.
        """
        return float(max(max(sizes) for sizes in self.sizes.to_list))

    @property
    def info(self) -> dict:
        """Dictionary collecting various properties of the grids."""
        num_cells = self.num_cells
        total_cells = int(np.prod(num_cells))
        return {
            "Nx": num_cells[0],
            "Ny": num_cells[1],
            "Nz": num_cells[2],
            "grid_points": total_cells,
            "min_grid_size": self.min_size,
            "max_grid_size": self.max_size,
            "computational_complexity": total_cells / self.min_size,
            "fine_mesh_info": [
                f"{dim}={loc:.4g} (size={size:.4g})"
                for (dim, loc), size in self.fine_mesh_info.items()
            ],
        }

    @property
    def _primal_steps(self) -> Coords:
        """Return primal steps of the cells in the :class:`Grid`.

        Returns
        -------
        :class:`Coords`
            Distances between each of the cell boundaries along each dimension.
        """
        return self.sizes

    @property
    def _dual_steps(self) -> Coords:
        """Return dual steps of the cells in the :class:`Grid`.

        Returns
        -------
        :class:`Coords`
            Distances between each of the cell centers along each dimension, with periodicity
            applied.
        """

        primal_steps = {dim: self._primal_steps.model_dump()[dim] for dim in "xyz"}
        dsteps = {key: (psteps + np.roll(psteps, 1)) / 2 for (key, psteps) in primal_steps.items()}

        return Coords(**dsteps)

    @property
    def yee(self) -> YeeGrid:
        """Return the :class:`YeeGrid` defining the yee cell locations for this :class:`Grid`.


        Returns
        -------
        :class:`YeeGrid`
            Stores coordinates of all of the components on the yee lattice.

        Example
        -------
        >>> x = np.linspace(-1, 1, 10)
        >>> y = np.linspace(-1, 1, 11)
        >>> z = np.linspace(-1, 1, 12)
        >>> coords = Coords(x=x, y=y, z=z)
        >>> grid = Grid(boundaries=coords)
        >>> yee_cells = grid.yee
        >>> Ex_positions = yee_cells.E.x
        """
        yee_e_kwargs = {key: self._yee_e(axis=axis) for axis, key in enumerate("xyz")}
        yee_h_kwargs = {key: self._yee_h(axis=axis) for axis, key in enumerate("xyz")}

        yee_e = FieldGrid(**yee_e_kwargs)
        yee_h = FieldGrid(**yee_h_kwargs)
        return YeeGrid(E=yee_e, H=yee_h)

    def __getitem__(self, coord_key: str) -> Coords:
        """quickly get the grid element by grid[key]."""

        if coord_key in ("centers", "sizes", "boundaries"):
            return getattr(self, coord_key)
        # Construct only the requested component; building the full Yee grid here
        # repeats unrelated coordinate validation for every adjoint sample set.
        if coord_key in ("Ex", "Ey", "Ez"):
            return self._yee_e(axis="xyz".index(coord_key[1]))
        if coord_key in ("Hx", "Hy", "Hz"):
            return self._yee_h(axis="xyz".index(coord_key[1]))
        keys = ["centers", "sizes", "boundaries", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
        raise SetupError(f"key {coord_key} not found in grid with {keys} ")

    def _yee_e(self, axis: Axis) -> Coords:
        """E field yee lattice sites for axis."""

        boundary_coords = self.boundaries.to_dict

        # initially set all to the minus bounds
        yee_coords = {key: self._min(val) for key, val in boundary_coords.items()}

        # average the axis index between the cell boundaries
        key = "xyz"[axis]
        yee_coords[key] = self._avg(boundary_coords[key])

        return Coords(**yee_coords)

    def _yee_h(self, axis: Axis) -> Coords:
        """H field yee lattice sites for axis."""

        boundary_coords = self.boundaries.to_dict

        # initially set all to centers
        yee_coords = {key: self._avg(val) for key, val in boundary_coords.items()}

        # set the axis index to the minus bounds
        key = "xyz"[axis]
        yee_coords[key] = self._min(boundary_coords[key])

        return Coords(**yee_coords)

    def discretize_inds(
        self, box: Box, extend: bool = False, relax_precision: bool = False
    ) -> list[tuple[int, int]]:
        """Start and stopping indexes for the cells that intersect with a :class:`~tidy3d.Box`.

        Parameters
        ----------
        box : :class:`~tidy3d.Box`
            Rectangular geometry within simulation to discretize.
        extend : bool = False
            If ``True``, ensure that the returned indexes extend sufficiently in every direction to
            be able to interpolate any field component at any point within the ``box``, for field
            components sampled on the Yee grid.
        relax_precision : bool = False
            If ``True``, relax the precision of the discretization to allow for small numerical
            differences between the box boundaries and the cell boundaries.

        Returns
        -------
        list[tuple[int, int]]
            The (start, stop) indexes of the cells that intersect with ``box`` in each of the three
            dimensions.
        """

        pts_min, pts_max = box.bounds
        boundaries = self.boundaries

        inds_list = []

        # for each dimension
        for axis, (pt_min, pt_max) in enumerate(zip(pts_min, pts_max)):
            bound_coords = np.array(boundaries.to_list[axis])
            if pt_min > pt_max:
                raise AssertionError("min point was greater than max point")

            # index of smallest coord greater than pt_max
            inds_gt_pt_max = np.where(bound_coords > pt_max)[0]
            ind_max = len(bound_coords) - 1 if len(inds_gt_pt_max) == 0 else inds_gt_pt_max[0]

            # index of largest coord less than or equal to pt_min
            inds_leq_pt_min = np.where(bound_coords <= pt_min)[0]
            ind_min = 0 if len(inds_leq_pt_min) == 0 else inds_leq_pt_min[-1]

            # handle extensions
            if ind_max > ind_min and extend:
                # Left side
                if pts_min[axis] < self.centers.to_list[axis][ind_min]:
                    # Box bounds on the left side are to the left of the closest grid center
                    ind_min -= 1

                # We always need an extra pixel on the right for the tangential components
                ind_max += 1

            # store indexes
            inds_list.append([ind_min, ind_max])

        if relax_precision:
            for dim in range(3):
                # Fix some corner cases when the box boundary is very close to
                # cell boundaries but due to finite precision is slightly smaller or larger
                cell_bounds = np.array(boundaries.to_list[dim])
                num_cells = len(cell_bounds) - 1
                min_ind = inds_list[dim][0]
                max_ind = inds_list[dim][1]
                box_min = pts_min[dim]
                box_max = pts_max[dim]
                # Check if the cell boundary after current min is close to the box min,
                # if it is close enough then choose that to be the new minimum cell index
                if min_ind + 1 < num_cells and grid_numerics.is_on_grid_boundary(
                    cell_bounds, min_ind + 1, box_min
                ):
                    inds_list[dim][0] += 1
                # Same but for the max cell boundary. If the current cell boundary is close to the box bounds,
                # then it is considered equal and the stop index should be incremented
                if max_ind < num_cells and grid_numerics.is_on_grid_boundary(
                    cell_bounds, max_ind, box_max
                ):
                    inds_list[dim][1] += 1

        return [(ind_min, ind_max) for ind_min, ind_max in inds_list]

    def extended_subspace(
        self,
        axis: Axis,
        ind_beg: int = 0,
        ind_end: int = 0,
        periodic: bool = True,
    ) -> Coords1D:
        """Pick a subspace of 1D boundaries within ``range(ind_beg, ind_end)``. If any indexes lie
        outside of the grid boundaries array, padding is used based on the boundary conditions.
        For periodic BCs, the zeroth and last element of the grid boundaries are identified.
        For other BCs, the zeroth and last element of the boundaries are a reflection plane.

        Parameters
        ----------
        axis : Axis
            Axis index along which to pick the subspace.
        ind_beg : int = 0
            Starting index for the subspace.
        ind_end : int = 0
            Ending index for the subspace.
        periodic : bool = True
            Whether to pad out of bounds indexes with a periodic or reflected pattern.

        Returns
        -------
        Coords1D
            The subspace of the grid along ``axis``.
        """

        coords = self.boundaries.to_list[axis]
        padded_coords = coords
        num_cells = coords.size - 1

        reverse = True
        while ind_beg < 0:
            if num_cells == 0:
                break
            if periodic or not reverse:
                offset = padded_coords[0] - coords[-1]
                padded_coords = np.concatenate([coords[:-1] + offset, padded_coords])
                reverse = True
            else:
                offset = padded_coords[0] + coords[0]
                padded_coords = np.concatenate([offset - coords[:0:-1], padded_coords])
                reverse = False
            ind_beg += num_cells
            ind_end += num_cells

        reverse = True
        while ind_end >= padded_coords.size:
            if num_cells == 0:
                break
            if periodic or not reverse:
                offset = padded_coords[-1] - coords[0]
                padded_coords = np.concatenate([padded_coords, coords[1:] + offset])
                reverse = True
            else:
                offset = padded_coords[-1] + coords[-1]
                padded_coords = np.concatenate([padded_coords, offset - coords[-2::-1]])
                reverse = False

        return padded_coords[ind_beg:ind_end]

    def snap_to_box_zero_dim(self, box: Box) -> Self:
        """Snap a grid to an exact box position for dimensions for which the box is size 0.
        If the box location is outside of the grid, an error is raised.

        Parameters
        ----------
        box : :class:`~tidy3d.Box`
            Box to use for the zero dim check.

        Returns
        -------
        class:`Grid`
            Snapped copy of the grid.
        """

        boundary_dict = self.boundaries.to_dict.copy()

        for dim, center, size in zip("xyz", box.center, box.size):
            # Overwrite grid boundaries with box center if box is size 0 along dimension
            if size == 0:
                if boundary_dict[dim][0] > center or boundary_dict[dim][-1] < center:
                    raise ValueError("Cannot snap grid to box center outside of grid domain.")
                boundary_dict[dim] = np.array([center, center])
        return self.updated_copy(boundaries=Coords(**boundary_dict))

    def _translated_copy(self, vector: Coordinate) -> Grid:
        """Translate the grid by a vector. Not officially supported as resulting
        grid may not be aligned with original Yee grid."""
        boundaries = Coords(
            x=self.boundaries.x + vector[0],
            y=self.boundaries.y + vector[1],
            z=self.boundaries.z + vector[2],
        )
        return self.updated_copy(boundaries=boundaries)

    def _get_geo_inds(
        self, geo: Geometry, span_inds: ArrayLike = None, expand_inds: int = 2
    ) -> NDArray:
        """
        Get ``geo_inds`` based on a geometry's bounding box, enlarged by ``expand_inds``.
        If ``span_inds`` is supplied, take the intersection of ``span_inds`` and ``geo``'s bounding
        box before the enlargement.

        Parameters
        ----------
        geo : Geometry
            The geometry whose bounding box is used to determine grid indices.
        span_inds : ArrayLike, optional
            Optional indices to restrict the region; the union with the geometry's bounding box is taken.
        expand_inds : int, default=2
            Number of grid cells to expand the region on each side.

        Returns
        -------
        np.ndarray
            The (start, stop) indexes of the cells for interpolation.
        """
        # only interpolate inside the bounding box
        geo_inds = self.discretize_inds(geo.bounding_box, extend=False)
        if span_inds is not None:
            geo_inds = np.array(
                [
                    [lower, upper]
                    for lower, upper in zip(
                        [max(geo_inds[i][0], span_inds[i][0]) for i in range(3)],
                        [min(geo_inds[i][1], span_inds[i][1]) for i in range(3)],
                    )
                ]
            )

        # expand `geo_inds` if requested
        num_xyz = [len(xyz) for xyz in self.yee.E.x.to_list]
        return np.array(
            [
                [lower, upper]
                for lower, upper in zip(
                    [max(geo_inds[i][0] - expand_inds, 0) for i in range(3)],
                    [min(geo_inds[i][1] + expand_inds, num_xyz[i]) for i in range(3)],
                )
            ]
        )
