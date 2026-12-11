"""Native dispatch and evidence comparison, independent of the scientific environments."""

import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .jsonio import loads
from .model import POSTERIOR_TOLERANCE, Problem, Refused, admit, digest, probabilities

BACKENDS = Path(__file__).with_name("backends")
WORKERS = {"pymdp": BACKENDS / "pymdp_worker.py", "rxinfer": BACKENDS / "rxinfer.jl"}


def catalog_identity(path: Path, source_sha: str, record_sha: str) -> dict:
    raw = path.read_bytes()
    catalog = loads(raw)
    if not isinstance(catalog, dict) or catalog.get("schema") != "gnn-model-catalog/v1":
        raise Refused("expected a gnn-model-catalog/v1 object")
    revision, entries = catalog.get("revision"), catalog.get("models")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise Refused("catalog requires a complete core Git revision")
    if not isinstance(entries, list):
        raise Refused("catalog requires model entries")
    matches = [
        row
        for row in entries
        if isinstance(row, dict)
        and (row.get("source_sha256"), row.get("record_sha256"))
        == (source_sha, record_sha)
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("id"), str):
        raise Refused("catalog must identify exactly one matching source and record")
    return {
        "catalog_sha256": digest(raw),
        "model_id": matches[0]["id"],
        "core_revision": revision,
    }


def plan(
    record_path: Path,
    source_path: Path,
    backend: str,
    observation: int,
    expected_record_digest: str | None = None,
    catalog: Path | None = None,
) -> tuple[dict, Problem | None]:
    receipt = {
        "schema": "gnn-execution-receipt/v1",
        "operation": "categorical-state-update",
        "backend": backend,
        "observation": observation,
        "executor_version": __version__,
        "worker_sha256": digest(WORKERS[backend].read_bytes()),
        "status": "refused",
        "tolerance": POSTERIOR_TOLERANCE,
    }
    try:
        raw = record_path.read_bytes()
        receipt["record_sha256"] = digest(raw)
        if (
            expected_record_digest is not None
            and receipt["record_sha256"] != expected_record_digest
        ):
            raise Refused("record bytes differ from the caller's pinned digest")
        receipt["source_sha256"] = digest(source_path.read_bytes())
        if catalog is not None:
            receipt.update(
                catalog_identity(
                    catalog, receipt["source_sha256"], receipt["record_sha256"]
                )
            )
        record = loads(raw)
        problem = admit(record, receipt["source_sha256"], observation)
        receipt["expected_posterior"] = problem.expected()
    except (OSError, ValueError, RecursionError) as exc:
        receipt["detail"] = str(exc)
        return receipt, None
    receipt["status"] = "planned"
    return receipt, problem


def compare(receipt: dict, posterior: Any) -> tuple[list[float], float]:
    expected = receipt["expected_posterior"]
    posterior = probabilities(posterior, len(expected), "native posterior")
    error = max(
        abs(actual - target) for actual, target in zip(posterior, expected, strict=True)
    )
    if abs(sum(posterior) - 1) > POSTERIOR_TOLERANCE or error > POSTERIOR_TOLERANCE:
        raise ValueError(
            f"native posterior outside tolerance (maximum absolute error {error})"
        )
    return posterior, error


def validate_runtime(backend: str, runtime: Any) -> None:
    required = (
        ("julia", "RxInfer")
        if backend == "rxinfer"
        else ("python", "inferactively-pymdp", "jax", "platform")
    )
    if not isinstance(runtime, dict) or not all(
        isinstance(runtime.get(k), str) and runtime[k] for k in required
    ):
        raise ValueError("worker omitted its runtime identity")


def output_digest(posterior: list[float], runtime: dict) -> str:
    output = {"posterior": posterior, "runtime": runtime}
    return digest(
        json.dumps(
            output, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def julia_project_identity(project: Path) -> dict:
    result = {}
    for filename in ("Project.toml", "Manifest.toml"):
        file = project / filename
        if file.is_file():
            result[filename.split(".")[0].lower() + "_sha256"] = digest(
                file.read_bytes()
            )
    return result


def invoke(
    command: list[str], payload: str, env: dict, timeout: float
) -> subprocess.CompletedProcess:
    # Julia can start its own precompile helpers. Keep them inside the same deadline.
    posix = os.name == "posix"
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        start_new_session=posix,
    ) as process:
        try:
            output, errors = process.communicate(payload, timeout=timeout)
        except BaseException:
            if posix:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.communicate()
            raise
        return subprocess.CompletedProcess(command, process.returncode, output, errors)


def run(
    receipt: dict,
    problem: Problem,
    executable: str | None = None,
    julia_project: Path | None = None,
    timeout: float = 600,
) -> dict:
    receipt = dict(receipt)
    backend = receipt["backend"]
    worker = WORKERS[backend]
    env = dict(os.environ)
    if backend == "pymdp":
        command = [executable or sys.executable, "-I", str(worker)]
        payload = json.dumps(
            {
                "D": problem.prior,
                "A": problem.likelihood,
                "observation": problem.observation,
            }
        )
        env.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="true", OPENBLAS_NUM_THREADS="1")
    else:
        project = julia_project or BACKENDS
        if not (project / "Project.toml").is_file():
            return {
                **receipt,
                "status": "unavailable",
                "detail": "Julia project is absent",
            }
        try:
            receipt.update(julia_project_identity(project))
        except OSError as exc:
            return {**receipt, "status": "failed", "detail": str(exc)}
        command = [
            executable or "julia",
            "--startup-file=no",
            "--pkgimages=no",
            f"--project={project.resolve()}",
            str(worker),
        ]
        header = f"{len(problem.likelihood)} {len(problem.prior)} {problem.observation}"
        rows = [" ".join(map(str, row)) for row in [problem.prior, *problem.likelihood]]
        payload = "\n".join([header, *rows]) + "\n"
        env.update(
            JULIA_NUM_THREADS="1",
            JULIA_NUM_PRECOMPILE_TASKS="1",
            OPENBLAS_NUM_THREADS="1",
            LOG_USING_RXINFER="false",
        )
    try:
        proc = invoke(command, payload, env, timeout)
    except FileNotFoundError:
        return {
            **receipt,
            "status": "unavailable",
            "detail": f"{backend} executable is absent",
        }
    except subprocess.TimeoutExpired:
        return {
            **receipt,
            "status": "failed",
            "detail": "native process exceeded its deadline",
        }
    except OSError as exc:
        return {**receipt, "status": "failed", "detail": str(exc)}
    if proc.returncode:
        return {
            **receipt,
            "status": "unavailable" if proc.returncode == 69 else "failed",
            "exit_code": proc.returncode,
            "detail": proc.stderr.strip()[-2400:],
        }
    try:
        result = loads(proc.stdout)
        if not isinstance(result, dict):
            raise TypeError("worker did not emit a result object")
        runtime = result.get("runtime")
        validate_runtime(backend, runtime)
        posterior, error = compare(receipt, result.get("posterior"))
        return {
            **receipt,
            "posterior": posterior,
            "runtime": runtime,
            "max_abs_error": error,
            "output_sha256": output_digest(posterior, runtime),
            "status": "passed",
        }
    except (ValueError, TypeError, RecursionError) as exc:
        return {**receipt, "status": "failed", "detail": str(exc)}


def verify(passed: Any, planned: dict, julia_project: Path | None = None) -> None:
    """Recheck local identity and numerical evidence without starting a native process."""
    if not isinstance(passed, dict) or passed.get("status") != "passed":
        raise ValueError("verification requires a passed receipt")
    if planned["status"] != "planned":
        raise ValueError(planned["detail"])
    if ("catalog_sha256" in passed) != ("catalog_sha256" in planned):
        raise ValueError("supply the same catalog that was used for the receipt")
    for key, value in planned.items():
        if key != "status" and passed.get(key) != value:
            raise ValueError(
                f"receipt differs from current inputs or implementation at {key}"
            )
    _, error = compare(planned, passed.get("posterior"))
    if error != passed.get("max_abs_error"):
        raise ValueError("reported numerical error differs from the verified error")
    validate_runtime(planned["backend"], passed.get("runtime"))
    if planned["backend"] == "rxinfer":
        identity = julia_project_identity(julia_project or BACKENDS)
        if "project_sha256" not in identity or any(
            passed.get(key) != identity.get(key)
            for key in ("project_sha256", "manifest_sha256")
        ):
            raise ValueError(
                "Julia project or manifest differs from the native receipt"
            )
    if output_digest(passed["posterior"], passed["runtime"]) != passed.get(
        "output_sha256"
    ):
        raise ValueError("native output digest differs from receipt")
