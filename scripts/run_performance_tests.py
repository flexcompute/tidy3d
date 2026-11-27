"""Run client benchmarks sequentially, with nominal budgets and failure-only retries."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tests.performance.reporting import METRICS, write_reports

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "tests/performance/nominals.json"


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def validate_config(config, root):
    """Reject invalid budgets and unsafe pytest arguments before starting any work."""
    _nonnegative(config["margin"], "margin")
    retries = config["retries"]
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a nonnegative integer")
    for group, settings in config.get("groups", {}).items():
        _nonnegative(settings.get("margin", config["margin"]), f"{group}.margin")
    cases = config["cases"]
    if not cases or len({case["test_id"] for case in cases}) != len(cases):
        raise ValueError("Cases must be nonempty and have unique pytest test IDs")
    for case in cases:
        test_file, separator, test_name = case["test_id"].partition("::")
        path = (root / test_file).resolve()
        if (
            not separator
            or not test_name
            or not test_file.startswith("tests/")
            or not path.is_relative_to(root.resolve() / "tests")
            or not path.is_file()
        ):
            raise ValueError(f"Invalid benchmark test ID: {case['test_id']}")
        if case["group"] not in config.get("groups", {}):
            raise ValueError(f"Unknown benchmark group: {case['group']}")
        for nominal in METRICS.values():
            if _nonnegative(case[nominal], nominal) == 0:
                raise ValueError(f"{nominal} must be positive")


def limits_for(config, case):
    margin = config["groups"][case["group"]].get("margin", config["margin"])
    return {metric: case[nominal] * (1 + margin) for metric, nominal in METRICS.items()}


def evaluate_attempts(attempts, limits):
    """Accept an attempt meeting both limits; execution failures never become passes."""
    if any(attempt["error"] for attempt in attempts):
        return "error", {}
    passing = [
        attempt
        for attempt in attempts
        if all(attempt[metric] <= limits[metric] for metric in METRICS)
    ]
    best = min(passing or attempts, key=lambda attempt: attempt["wall_time_s"])
    measured = {metric: best[metric] for metric in METRICS}
    if not passing:
        return "failed", measured
    return ("passed_after_retry" if len(attempts) > 1 else "passed"), measured


def run_attempt(test_id, directory, root, timeout):
    """Execute one exact pytest node in a fresh interpreter; preserve its raw output."""
    directory.mkdir(parents=True)
    result_path = directory / "measurement.json"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-o",
        "addopts=",
        "-n",
        "0",
        "--no-cov",
        "--no-testmon",
        "-p",
        "no:cacheprovider",
        "-m",
        "not numerical and not generate_profile",
        "--",
        test_id,
    ]
    env = {
        **os.environ,
        "PYTEST_ADDOPTS": "",
        "TIDY3D_PERFORMANCE_RESULT": str(result_path),
        "TIDY3D_PERFORMANCE_ARTIFACT_DIR": str(directory / "artifacts"),
    }
    attempt = {"test_id": test_id, "error": None, "returncode": None}
    with (directory / "pytest.log").open("w", encoding="utf8") as log:
        try:
            completed = subprocess.run(
                command,
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            attempt["returncode"] = completed.returncode
            if result_path.exists():
                measurement = json.loads(result_path.read_text(encoding="utf8"))
                if measurement["test_id"] != test_id:
                    raise ValueError("Measurement test ID does not match the requested case")
                for metric in METRICS:
                    _nonnegative(measurement[metric], metric)
                attempt.update(measurement)
            if completed.returncode:
                attempt["error"] = f"pytest exited with {completed.returncode}; see pytest.log"
            elif not result_path.exists():
                attempt["error"] = "Missing measurement (including skipped or deselected tests)"
        except subprocess.TimeoutExpired:
            attempt["error"] = f"Timed out after {timeout} seconds"
        except (OSError, ValueError, KeyError) as exc:
            attempt["error"] = str(exc)
    return attempt


def run_suite(config, output, *, root=REPO_ROOT, timeout=600, calibrate=False):
    validate_config(config, root)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be positive and finite")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
        ).stdout.strip()
    )
    report = {
        "commit": commit,
        "dirty": dirty,
        "hostname": platform.node(),
        "python": platform.python_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "calibrate" if calibrate else "check",
        "run_url": (
            f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
            f"{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/"
            f"{os.environ.get('GITHUB_RUN_ID', '')}"
        )
        if os.environ.get("GITHUB_RUN_ID")
        else None,
        "configuration": config,
        "cases": [],
    }
    write_reports(output, report)
    for case in config["cases"]:
        limits = limits_for(config, case)
        margin = config["groups"][case["group"]].get("margin", config["margin"])
        record = {
            **case,
            "margin": margin,
            **{f"limit_{metric}": value for metric, value in limits.items()},
            "attempts": [],
            "status": "pending",
            "measured": {},
        }
        report["cases"].append(record)
    # Finish each round before retrying breaches, separating attempts in time.
    for attempt_index in range(1 if calibrate else 1 + config["retries"]):
        for case_index, record in enumerate(report["cases"]):
            if record["status"] not in ("pending", "failed"):
                continue
            limits = {metric: record[f"limit_{metric}"] for metric in METRICS}
            directory = output / "attempts" / f"{case_index:03d}-{attempt_index + 1}"
            attempt = run_attempt(record["test_id"], directory, root, timeout)
            record["attempts"].append(attempt)
            status, measured = evaluate_attempts(record["attempts"], limits)
            record.update(status=status, measured=measured)
            if calibrate and status != "error":
                record["status"] = "calibrated"
            write_reports(output, report)
            print(f"{record['status']}: {record['test_id'].removeprefix('tests/')}", flush=True)
    failed = any(case["status"] in ("failed", "error") for case in report["cases"])
    if calibrate and not failed:
        candidate = json.loads(json.dumps(config))
        candidate["calibration"] = {
            key: report[key] for key in ("commit", "dirty", "hostname", "timestamp")
        }
        for case, result in zip(candidate["cases"], report["cases"]):
            for metric, nominal in METRICS.items():
                case[nominal] = result["measured"][metric]
        (output / "nominals.candidate.json").write_text(
            json.dumps(candidate, indent=2) + "\n", encoding="utf8"
        )
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True, help="New artifact directory")
    parser.add_argument("--group", action="append", help="Run only these benchmark groups")
    parser.add_argument("--timeout", type=float, default=600, help="Seconds per attempt")
    parser.add_argument("--calibrate", action="store_true", help="Export candidate nominals only")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    if args.group:
        unknown = set(args.group) - config["groups"].keys()
        if unknown:
            parser.error(f"Unknown groups: {sorted(unknown)}")
        config["cases"] = [case for case in config["cases"] if case["group"] in args.group]
    return run_suite(config, args.output, timeout=args.timeout, calibrate=args.calibrate)


if __name__ == "__main__":
    raise SystemExit(main())
