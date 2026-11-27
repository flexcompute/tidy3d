"""Trace validation cases on this checkout and on released versions, then compare them.

``run`` probes each case in a fresh process, first for each ``--versions`` release and then
for this checkout, and writes ``traceback.json``, ``traceback.md`` and raw ``.prof`` files.
A release runs from a ``tidy3d==<version>`` environment resolved from PyPI at run time, on
this interpreter's Python by default, and from its tag's ``tests`` tree with this checkout's
``tests/performance/validation`` copied in. ``compare`` diffs two ``run`` outputs, for
example this week's against last week's.

Tracebacks are informational. A slow case never fails them, and neither does a release that
cannot be installed or traced; that release's cases are reported as errors. ``run`` exits
non-zero only when a case errors or is absent on this checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from io import BytesIO
from pathlib import Path

from tests.performance.validation.cases import CASES, DEFAULT_VARIANT, VARIANTS
from tests.performance.validation.report import compare, render

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path("tests/performance/validation")
# Release numbers only: versions become directory names, tag names and requirements.
VERSION = re.compile(r"[0-9]+(\.[0-9]+)*((a|b|rc)[0-9]+)?(\.(post|dev)[0-9]+)?")
# Third-party imports of the release test modules that build the cases; ``tidy3d`` brings
# its own runtime dependencies.
RELEASE_PACKAGES = (
    "trimesh",
    "pytest",
    "responses",
    "matplotlib",
    "networkx",
    "rtree",
    "shapely",
    "gdstk",
)
SHARED_FIXTURES = (Path("tests/data/two_boxes_separate.stl"),)
# Release test trees are exported without Git LFS content; fixtures above are copied instead.
NO_LFS = (
    "-c",
    "filter.lfs.smudge=",
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.required=false",
)


def _git(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *NO_LFS, *args],
        cwd=cwd,
        capture_output=True,
        check=True,
        env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"},
    )


def prepare_release(version: str, directory: Path, python: str) -> tuple[str, Path]:
    """Install a release and export its tag's tests; return its interpreter and client root."""
    tag = f"tidy3d-v{version}"
    if subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    ).returncode:
        _git("fetch", "--depth=1", "origin", "tag", tag)
    client = _git("rev-parse", "--show-prefix").stdout.decode().strip().rstrip("/")
    top = Path(_git("rev-parse", "--show-toplevel").stdout.decode().strip())
    # Git limits archives to the working directory, so export from the top level.
    archive = _git(
        "archive",
        "--format=tar",
        "--prefix=tests/",
        f"{tag}:{client + '/' if client else ''}tests",
        cwd=top,
    ).stdout
    root = directory / "src"
    with tarfile.open(fileobj=BytesIO(archive)) as tar:
        tar.extractall(root)
    for fixture in SHARED_FIXTURES:
        shutil.copy2(REPO_ROOT / fixture, root / fixture)
    shutil.copytree(REPO_ROOT / HARNESS, root / HARNESS, dirs_exist_ok=True)
    (root / HARNESS.parent / "__init__.py").touch()
    venv = directory / "venv"
    subprocess.run(["uv", "venv", "-q", "--python", python, str(venv)], check=True)
    interpreter = str(venv / "bin" / "python")
    # Wheels only, so installing never runs a package's build code.
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "-q",
            "--no-build",
            "--python",
            interpreter,
            f"tidy3d=={version}",
            *RELEASE_PACKAGES,
        ],
        check=True,
    )
    return interpreter, root


def probe(interpreter, root, case, variant, repeats, output, timeout) -> dict:
    """Run one case in a fresh interpreter; a crash or timeout becomes an error record."""
    record_path = output / "records" / f"{case}.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    (output / "profiles").mkdir(exist_ok=True)
    command = [
        interpreter,
        "-m",
        "tests.performance.validation.probe",
        *("--case", case, "--variant", variant, "--repeats", str(repeats)),
        *("--output", str(record_path), "--profile", str(output / "profiles" / f"{case}.prof")),
    ]
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    reason = "no record; see log"
    with (output / "records" / f"{case}.log").open("w", encoding="utf8") as log:
        try:
            subprocess.run(
                command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            reason = "timed out"
    if record_path.exists():
        return json.loads(record_path.read_text(encoding="utf8"))
    return {"case": case, "variant": variant, "status": "error", "reason": reason}


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = args.case or list(CASES)
    targets = [(version, version) for version in args.versions]
    targets.append(("head", f"head ({metadata.version('tidy3d')})"))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    summary = {
        "commit": commit,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "variant": args.variant,
        "records": [],
    }
    for role, label in targets:
        directory = output / "versions" / role
        directory.mkdir(parents=True)
        # Release environments stay outside the artifact directory and never outlive a run.
        with tempfile.TemporaryDirectory(prefix=f"tidy3d-{role}-") as environment:
            try:
                if role == "head":
                    interpreter, root = sys.executable, REPO_ROOT
                else:
                    interpreter, root = prepare_release(role, Path(environment), args.python)
            except (subprocess.CalledProcessError, OSError, tarfile.TarError) as exc:
                reason = f"release setup failed: {exc}"
                records = [
                    {"case": case, "variant": args.variant, "status": "error", "reason": reason}
                    for case in cases
                ]
            else:
                records = [
                    probe(
                        interpreter, root, case, args.variant, args.repeats, directory, args.timeout
                    )
                    for case in cases
                ]
        for record in records:
            summary["records"].append({**record, "role": role, "label": label})
            print(f"{label}: {record['case']}: {record['status']}", flush=True)
        # Written after every version, so a timeout still leaves the versions traced so far.
        (output / "traceback.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8"
        )
        (output / "traceback.md").write_text(render(summary["records"]) + "\n", encoding="utf8")
    # Every case exists on the checkout, so absent there means a broken builder.
    return int(any(r["role"] == "head" and r["status"] != "ok" for r in summary["records"]))


def run_compare(args: argparse.Namespace) -> int:
    def load(directory: Path) -> list[dict]:
        return json.loads((directory / "traceback.json").read_text(encoding="utf8"))["records"]

    markdown = compare(load(args.before), load(args.after), threshold=args.threshold)
    if args.output:
        args.output.write_text(markdown + "\n", encoding="utf8")
    print(markdown)
    return 0


def _versions(value: str) -> list[str]:
    versions = list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))
    invalid = [version for version in versions if not VERSION.fullmatch(version)]
    if invalid:
        raise argparse.ArgumentTypeError(f"Not a release version: {', '.join(invalid)}")
    return versions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    traced = commands.add_parser("run", help="Trace cases on this checkout and on releases")
    traced.add_argument("--output", type=Path, required=True, help="New artifact directory")
    traced.add_argument(
        "--versions",
        type=_versions,
        default=[],
        help="Comma-separated PyPI releases to compare with, such as 2.12.0",
    )
    traced.add_argument("--case", action="append", choices=sorted(CASES), help="Default: all")
    traced.add_argument("--variant", default=DEFAULT_VARIANT, choices=sorted(VARIANTS))
    traced.add_argument("--repeats", type=int, default=5)
    traced.add_argument("--timeout", type=float, default=900, help="Seconds per case and version")
    traced.add_argument(
        "--python",
        default=f"{sys.version_info.major}.{sys.version_info.minor}",
        help="Python for release environments; defaults to this interpreter's version",
    )
    traced.set_defaults(handler=run)
    diffed = commands.add_parser("compare", help="Diff two run outputs")
    diffed.add_argument("before", type=Path)
    diffed.add_argument("after", type=Path)
    diffed.add_argument("--threshold", type=float, default=0.1, help="Relative stage change")
    diffed.add_argument("--output", type=Path)
    diffed.set_defaults(handler=run_compare)
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
