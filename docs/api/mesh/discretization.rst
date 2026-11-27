.. currentmodule:: tidy3d

Grid Specification
--------------------

Heat, conduction and charge simulations run on an unstructured mesh set by
``HeatChargeSimulation.grid_spec``. ``UniformUnstructuredGrid`` uses one mesh size ``dl``,
refined only along the edges of objects that are too short or too curved for
``min_edges_per_side`` or ``min_edges_per_circumference`` segments of that size.
``DistanceUnstructuredGrid`` refines the mesh near material interfaces.
``AutoUnstructuredGrid`` sets every mesh size relative to one reference size and refines
interfaces between regions with different properties automatically. In these two grids,
refinement regions and lines refine the mesh locally, for example at a p-n junction inside
one semiconductor medium, which is not a material interface.

.. autosummary::
   :toctree: ../_autosummary/
   :template: module.rst

   UniformUnstructuredGrid
   DistanceUnstructuredGrid
   AutoUnstructuredGrid
   GridRefinementRegion
   GridRefinementLine
   RelativeGridRefinementRegion
   RelativeGridRefinementLine
   InterfaceRefinementSpec
