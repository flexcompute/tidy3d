"""Run web submissions on this machine instead of the server when ``config.run.backend`` is
``"local"``. FDTD simulations go to the runner named by ``config.run.local_runner``.

Before a run, a simulation passes the checks a server upload runs
(:meth:`.Simulation.validate_pre_upload`), or a runner's own ``validate`` that makes them, so a
script fails at the same point on either backend and a batch is refused before any of it
runs."""

from __future__ import annotations

import os
import pkgutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from tidy3d.components.simulation import Simulation
from tidy3d.config import config
from tidy3d.exceptions import WebError
from tidy3d.log import log

if TYPE_CHECKING:
    from collections.abc import Callable
    from os import PathLike

    from tidy3d.components.types.workflow import WorkflowOperationType

    Runner = Callable[[Simulation, str], object]


def is_local() -> bool:
    """Whether web runs execute locally instead of on the server."""
    return config.run.backend == "local"


def reject_server_request(action: str) -> None:
    """Refuse ``action``, which would create something on the server, while the backend is
    local, so nothing runs there silently."""
    if is_local():
        raise WebError(
            f"'config.run.backend' is 'local', so {action} was refused. 'web.run', "
            "'web.run_async', 'Job.run' and 'Batch.run' run FDTD simulations locally; set "
            "'td.config.run.backend = \"cloud\"' to use the server."
        )


def runner_for(simulation: WorkflowOperationType) -> Runner:
    """The runner for ``simulation``. Raises if there is none, so callers can check a whole
    batch before anything runs."""
    if not isinstance(simulation, Simulation):
        raise WebError(
            f"The local backend runs only FDTD 'Simulation' objects, not "
            f"'{type(simulation).__name__}'. Set 'td.config.run.backend = \"cloud\"' to run it "
            "on the server."
        )
    spec = config.run.local_runner
    if spec is None:
        raise WebError(
            "Running an FDTD 'Simulation' locally needs a runner: set "
            "'config.run.local_runner', or set 'td.config.run.backend = \"cloud\"' to run it on "
            "the server."
        )
    try:
        return pkgutil.resolve_name(spec)
    except (ImportError, AttributeError, ValueError) as exc:
        raise WebError(
            f"'config.run.local_runner' is '{spec}', which could not be loaded: {exc}"
        ) from exc


def check(simulation: WorkflowOperationType) -> None:
    """Raise if ``simulation`` cannot run locally, before anything runs, so callers can check a
    whole batch first. A runner's own ``validate`` makes the checks; for a runner without one,
    they are the checks a server upload runs."""
    runner = runner_for(simulation)
    validate = getattr(runner, "validate", None)
    if validate is not None:
        validate(simulation)
    else:
        simulation.validate_pre_upload()


def run_local(simulation: WorkflowOperationType, path: PathLike, task_name: str) -> None:
    """Run one simulation and write its data to ``path``, replacing a file there only once the
    run has succeeded."""
    runner = runner_for(simulation)
    # a runner with 'validate' makes its checks again when it runs
    if getattr(runner, "validate", None) is None:
        simulation.validate_pre_upload()
    path = Path(path)
    log.info(f"Running '{task_name}' locally.")
    # a failed run leaves an earlier file at 'path' intact, and a runner that writes nothing
    # cannot pass that file off as this run's data
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tidy3d-local-") as work_dir:
        output = Path(work_dir) / path.name
        runner(simulation, str(output))
        if not output.exists():
            raise WebError(f"The local runner did not write the data of '{task_name}'.")
        os.replace(output, path)
