"""Limits and warning thresholds for FDTD simulations."""

from __future__ import annotations

from flexcompute.solver.fdtd.schema.validation_schema import (
    MAX_CELLS_TIMES_STEPS,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_DIFFRACTION_ORDER_GRID_SIZE,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_GRID_CELLS,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_MONITOR_FREQUENCY_RANGE_PARAMETER,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_MONITOR_INTERNAL_DATA_SIZE_GB,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_NUM_SOURCES,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_SIMULATION_DATA_SIZE_GB,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_TIME_MONITOR_STEPS,  # noqa: F401 - re-exported; the limit lives once in core
    MAX_TIME_STEPS,  # noqa: F401 - re-exported; the limit lives once in core
    MIN_GRIDS_PER_WVL,  # noqa: F401 - re-exported; the limit lives once in core
    MIN_MONITOR_FREQUENCY_RANGE_PARAMETER,  # noqa: F401 - re-exported; the limit lives once in core
    THIN_LENS_FIELD_COMPONENTS,  # noqa: F401 - re-exported; the limit lives once in core
    THIN_LENS_MONITOR_SETUP_EVALUATIONS,  # noqa: F401 - re-exported; the limit lives once in core
    THIN_LENS_SOURCE_SETUP_EVALUATIONS,  # noqa: F401 - re-exported; the limit lives once in core
    WARN_MODE_NUM_CELLS,  # noqa: F401 - re-exported; the limit lives once in core
    WARN_MONITOR_DATA_SIZE_GB,  # noqa: F401 - re-exported; the limit lives once in core
    WARN_SIM_DOMAIN_CELLS_EXCLUDING_PML,  # noqa: F401 - re-exported; the limit lives once in core
    WARN_TIME_STEPS,  # noqa: F401 - re-exported; the limit lives once in core
)

from tidy3d.constants import inf

MAX_ADJOINT_SAMPLE_SETS_SIZE_GB = 5
NUM_CELLS_WARN_EPSILON = 100_000_000
NUM_STRUCTURES_WARN_EPSILON = 10_000
PML_HEIGHT_FOR_0_DIMS = inf
FIXED_ANGLE_DT_SAFETY_FACTOR = 0.9
RF_FREQ_WARNING = 300e9
MODAL_PEC_FRAME_NAME_PREFIX = "__tidy3d_modal_pec_frame_"
