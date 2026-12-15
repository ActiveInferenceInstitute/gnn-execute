"""Native dispatch and evidence comparison, independent of the scientific environments."""

import json
import os
import re
import signal
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import __version__
from .jsonio import loads
from .model import (
    POSTERIOR_TOLERANCE,
    ControlledProblem,
    Problem,
    Refused,
    admit,
    admit_controlled,
    digest,
    probabilities,
)

BACKENDS = Path(__file__).with_name("backends")
WORKERS = {"pymdp": BACKENDS / "pymdp_worker.py", "rxinfer": BACKENDS / "rxinfer.jl"}
CONTROLLED_WORKERS = {
    "pymdp": BACKENDS / "pymdp_controlled.py",
    "rxinfer": BACKENDS / "rxinfer_controlled.jl",
}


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


def _selector_matches(actual: Any, expected: int | list[int]) -> bool:
    """Match an admitted selector without equating JSON booleans or floats to indices."""
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and all(type(index) is int for index in actual)
            and actual == expected
        )
    return type(actual) is int and actual == expected


def controlled_reference_identity(path: Path, receipt: dict, record: dict) -> dict:
    raw = path.read_bytes()
    reference = loads(raw)
    if not isinstance(reference, dict) or reference.get("schema") != "gnn-controlled-reference/v1":
        raise Refused("expected a gnn-controlled-reference/v1 object for controlled filtering")
    if any(reference.get(key) != receipt[key] for key in ("source_sha256", "record_sha256")):
        raise Refused("controlled reference does not identify the supplied source and record")
    model_id, revision = reference.get("model_id"), reference.get("reader_revision")
    reader = record.get("gnn")
    if (
        not isinstance(model_id, str)
        or not model_id
        or not isinstance(revision, str)
        or not re.fullmatch(r"[a-f0-9]{40}", revision)
        or not isinstance(reader, dict)
        or reader.get("commit") != revision
    ):
        raise Refused("controlled reference model identity or reader revision differs")
    axes = record["extraction"]["matrix_provenance"]["B"]["declared_order"]
    if reference.get("transition_axes") != axes:
        raise Refused("controlled reference transition axes differ from the record")
    cases = reference.get("cases")
    if not isinstance(cases, list):
        raise Refused("controlled reference requires cases")
    matches = [
        row for row in cases
        if isinstance(row, dict)
        and all(
            _selector_matches(row.get(key), receipt[key])
            for key in ("observations", "actions")
        )
    ]
    if len(matches) != 1:
        raise Refused("controlled reference must identify exactly one matching selector")
    posteriors = matches[0].get("posteriors")
    if not isinstance(posteriors, list) or any(
        not isinstance(row, list) or any(not isinstance(value, str) for value in row)
        for row in posteriors
    ):
        raise Refused("controlled reference requires rational posterior strings")
    try:
        expected = [[float(Fraction(value)) for value in row] for row in posteriors]
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise Refused("controlled reference has invalid rational posteriors") from exc
    if expected != receipt["expected_posteriors"]:
        raise Refused("controlled reference posteriors differ from the independent filter")
    return {"catalog_sha256": digest(raw), "model_id": model_id, "core_revision": revision}


def plan(
    record_path: Path,
    source_path: Path,
    backend: str,
    observation: int | None,
    expected_record_digest: str | None = None,
    catalog: Path | None = None,
    *,
    observations: list[int] | None = None,
    actions: list[int] | None = None,
) -> tuple[dict, Problem | ControlledProblem | None]:
    receipt = {
        "schema": "gnn-execution-receipt/v1",
        "operation": "categorical-state-update",
        "backend": backend,
        "executor_version": __version__,
        "status": "refused",
        "tolerance": POSTERIOR_TOLERANCE,
    }
    controlled = observations is not None or actions is not None
    if controlled:
        receipt.update(
            schema="gnn-execution-receipt/v2",
            operation="categorical-controlled-filter",
            observations=observations,
            actions=actions,
        )
    else:
        receipt["observation"] = observation
    worker = (CONTROLLED_WORKERS if controlled else WORKERS)[backend]
    try:
        receipt["worker_sha256"] = digest(worker.read_bytes())
        raw = record_path.read_bytes()
        receipt["record_sha256"] = digest(raw)
        if (
            expected_record_digest is not None
            and receipt["record_sha256"] != expected_record_digest
        ):
            raise Refused("record bytes differ from the caller's pinned digest")
        receipt["source_sha256"] = digest(source_path.read_bytes())
        if catalog is not None and not controlled:
            receipt.update(
                catalog_identity(
                    catalog, receipt["source_sha256"], receipt["record_sha256"]
                )
            )
        record = loads(raw)
        if controlled:
            if observation is not None or observations is None or actions is None:
                raise Refused("choose either --observation or --observations and --actions")
            problem = admit_controlled(record, receipt["source_sha256"], observations, actions)
            receipt["expected_posteriors"] = problem.expected()
            receipt["state_labels"] = [
                f"state[{i}]" for i in range(len(problem.initial.prior))
            ]
            if catalog is not None:
                receipt.update(controlled_reference_identity(catalog, receipt, record))
        else:
            problem = admit(record, receipt["source_sha256"], observation)
            receipt["expected_posterior"] = problem.expected()
    except (OSError, ValueError, RecursionError) as exc:
        receipt["detail"] = str(exc)
        return receipt, None
    receipt["status"] = "planned"
    return receipt, problem


def compare(receipt: dict, posterior: Any) -> tuple[list[float], float]:
    posterior, error = compare_vector(receipt["expected_posterior"], posterior)
    return posterior, error


def compare_vector(expected: list[float], posterior: Any) -> tuple[list[float], float]:
    posterior = probabilities(posterior, len(expected), "native posterior")
    error = max(
        abs(actual - target) for actual, target in zip(posterior, expected, strict=True)
    )
    if abs(sum(posterior) - 1) > POSTERIOR_TOLERANCE or error > POSTERIOR_TOLERANCE:
        raise ValueError(
            f"native posterior outside tolerance (maximum absolute error {error})"
        )
    return posterior, error


def compare_steps(receipt: dict, posteriors: Any) -> tuple[list[list[float]], float]:
    expected = receipt["expected_posteriors"]
    if not isinstance(posteriors, list) or len(posteriors) != len(expected):
        raise ValueError("worker must return one posterior per observation")
    comparisons = [
        compare_vector(target, observed)
        for target, observed in zip(expected, posteriors, strict=True)
    ]
    return [row for row, _ in comparisons], max(error for _, error in comparisons)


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


def output_digest(posterior: Any, runtime: dict, *, field: str = "posterior") -> str:
    output = {field: posterior, "runtime": runtime}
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
    problem: Problem | ControlledProblem,
    executable: str | None = None,
    julia_project: Path | None = None,
    timeout: float = 600,
) -> dict:
    receipt = dict(receipt)
    backend = receipt["backend"]
    controlled = isinstance(problem, ControlledProblem)
    worker = (CONTROLLED_WORKERS if controlled else WORKERS)[backend]
    initial = problem.initial if controlled else problem
    posteriors = "posteriors" if controlled else "posterior"
    env = dict(os.environ)
    if backend == "pymdp":
        command = [executable or sys.executable, "-I", str(worker)]
        inputs = {"D": initial.prior, "A": initial.likelihood}
        if controlled:
            inputs.update(
                B=problem.transition,
                observations=[initial.observation, problem.next_observation],
                actions=[problem.action],
            )
        else:
            inputs["observation"] = initial.observation
        payload = json.dumps(inputs)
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
        header = f"{len(initial.likelihood)} {len(initial.prior)}"
        rows = [initial.prior, *initial.likelihood]
        if controlled:
            header += (
                f" {len(problem.transition[0][0])} {initial.observation}"
                f" {problem.next_observation} {problem.action}"
            )
            rows.extend(
                [value for actions in row for value in actions]
                for row in problem.transition
            )
        else:
            header += f" {initial.observation}"
        rows = [" ".join(map(str, row)) for row in rows]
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
        comparator = compare_steps if controlled else compare
        posterior, error = comparator(receipt, result.get(posteriors))
        return {
            **receipt,
            posteriors: posterior,
            "runtime": runtime,
            "max_abs_error": error,
            "output_sha256": output_digest(posterior, runtime, field=posteriors),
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
        if key == "status":
            continue
        actual = passed.get(key)
        if key in ("observation", "observations", "actions"):
            matches = _selector_matches(actual, value)
        else:
            matches = actual == value
        if not matches:
            raise ValueError(
                f"receipt differs from current inputs or implementation at {key}"
            )
    controlled = planned["schema"] == "gnn-execution-receipt/v2"
    comparator = compare_steps if controlled else compare
    field = "posteriors" if controlled else "posterior"
    _, error = comparator(planned, passed.get(field))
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
    if output_digest(passed[field], passed["runtime"], field=field) != passed.get(
        "output_sha256"
    ):
        raise ValueError("native output digest differs from receipt")
