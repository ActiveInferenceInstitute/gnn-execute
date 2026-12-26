"""Native dispatch and evidence comparison, independent of the scientific environments."""

import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import tomllib
from fractions import Fraction
from pathlib import Path
from typing import Any
from uuid import UUID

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
_SAFE_ENV = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "SYSTEMROOT",
    "WINDIR",
)
_CREDENTIAL_ENV = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|CREDENTIALS|"
    r"API_KEY|ACCESS_KEY|AUTH|OAUTH|COOKIE|SESSION|PRIVATE)(?:_|$)",
    re.IGNORECASE,
)


def worker_environment(backend: str) -> dict[str, str]:
    """Construct an allowlisted worker environment without host secrets or controls."""
    env = {
        key: os.environ[key]
        for key in _SAFE_ENV
        if key in os.environ and not _CREDENTIAL_ENV.search(key)
    }
    if backend == "rxinfer":
        depot = os.environ.get("JULIA_DEPOT_PATH")
        if depot:
            env["JULIA_DEPOT_PATH"] = depot
        env.update(
            JULIA_LOAD_PATH="@:@stdlib",
            JULIA_NUM_THREADS="1",
            JULIA_NUM_PRECOMPILE_TASKS="1",
            OPENBLAS_NUM_THREADS="1",
            LOG_USING_RXINFER="false",
        )
    else:
        env.update(
            JAX_PLATFORMS="cpu",
            JAX_ENABLE_X64="true",
            OPENBLAS_NUM_THREADS="1",
        )
    return env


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


def _json_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON values without equating booleans, numeric forms or signed zeros."""
    if type(expected) is bool:
        return type(actual) is bool and actual == expected
    if type(expected) is int:
        return type(actual) is int and actual == expected
    if type(expected) is float:
        return (
            type(actual) is float
            and actual == expected
            and (
                actual != 0.0
                or math.copysign(1.0, actual) == math.copysign(1.0, expected)
            )
        )
    if expected is None:
        return actual is None
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                _json_equal(item, target)
                for item, target in zip(actual, expected, strict=True)
            )
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_json_equal(actual[key], expected[key]) for key in expected)
        )
    return type(actual) is type(expected) and actual == expected


def _rational_tensor(value: Any, name: str, *, strings: bool) -> Any:
    """Convert a nested tensor to exact rationals, rejecting malformed leaves."""
    if isinstance(value, list):
        return [_rational_tensor(item, name, strings=strings) for item in value]
    if strings:
        if not isinstance(value, str):
            raise Refused(f"controlled reference {name} requires rational strings")
        source = value
    else:
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            source = str(value)
        else:
            raise Refused(f"record extraction {name} requires finite numeric values")
    try:
        return Fraction(source)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise Refused(f"{name} has an invalid rational value") from exc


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
    extraction = record.get("extraction")
    if not isinstance(extraction, dict):
        raise Refused("controlled reference requires a model extraction")
    for name, key in (("D", "D_vector"), ("A", "A_matrix"), ("B", "B_matrix")):
        if _rational_tensor(
            reference.get(name), name, strings=True
        ) != _rational_tensor(extraction.get(key), key, strings=False):
            raise Refused(
                f"controlled reference {name} differs from the record extraction"
            )
    cases = reference.get("cases")
    if not isinstance(cases, list):
        raise Refused("controlled reference requires cases")
    matches = [
        row for row in cases
        if isinstance(row, dict)
        and all(
            _json_equal(row.get(key), receipt[key])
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


_MAX_DEPENDENCY_DEPTH = 64
_JULIA_VERSIONED_MANIFEST = "Manifest-v1.13.toml"


def _hash_path_dependency_directory(
    hasher, directory: Path, prefix: Path, active: set[Path], depth: int
) -> None:
    if depth > _MAX_DEPENDENCY_DEPTH:
        raise ValueError("Julia path dependency exceeds symbolic link depth limit")
    identity = directory.resolve()
    if identity in active:
        raise ValueError("Julia path dependency contains a symbolic link cycle")
    active.add(identity)
    subdirectories = []
    try:
        for entry in sorted(directory.iterdir(), key=lambda item: item.name):
            relative_path = prefix / entry.name
            relative = relative_path.as_posix().encode()
            if entry.is_symlink():
                target = os.readlink(entry)
                try:
                    resolved = entry.resolve()
                except (OSError, RuntimeError) as exc:
                    raise ValueError(
                        "Julia path dependency contains an unreadable symbolic link"
                    ) from exc
                if resolved.is_dir():
                    hasher.update(
                        b"symlink-dir\0"
                        + relative
                        + b"\0"
                        + target.encode()
                        + b"\0"
                    )
                    _hash_path_dependency_directory(
                        hasher, resolved, relative_path, active, depth + 1
                    )
                elif resolved.is_file():
                    hasher.update(b"file\0" + relative + b"\0")
                    hasher.update(b"symlink\0" + target.encode() + b"\0")
                    hasher.update(resolved.read_bytes())
                    hasher.update(b"\0")
                else:
                    hasher.update(
                        b"symlink\0" + relative + b"\0" + target.encode() + b"\0"
                    )
            elif entry.is_dir():
                subdirectories.append((entry, relative_path))
            elif entry.is_file():
                hasher.update(b"file\0" + relative + b"\0")
                hasher.update(entry.read_bytes())
                hasher.update(b"\0")
            else:
                hasher.update(b"other\0" + relative + b"\0")
        for subdirectory, relative_path in subdirectories:
            _hash_path_dependency_directory(
                hasher, subdirectory, relative_path, active, depth
            )
    finally:
        active.remove(identity)


def _path_dependency_digest(path: Path) -> str:
    root = path.resolve()
    if not root.exists():
        raise FileNotFoundError("Julia path dependency is absent")
    if root.is_file():
        return digest(root.read_bytes())
    if not root.is_dir():
        raise ValueError("Julia path dependency is neither a file nor a directory")
    hasher = hashlib.sha256()
    _hash_path_dependency_directory(hasher, root, Path(), set(), 0)
    return "sha256:" + hasher.hexdigest()


def _julia_dependency_paths(
    manifest: dict, project: Path, *, strict: bool = True
) -> dict[str, list[tuple[Any, Path]]]:
    paths: dict[str, list[tuple[Any, Path]]] = {}

    def invalid(detail: str) -> None:
        if strict:
            raise ValueError(detail)

    def add(name: str, entry: dict) -> None:
        raw = entry["path"]
        if not isinstance(raw, str) or not raw:
            invalid("Julia path dependency requires a nonempty path")
            return
        paths.setdefault(name, []).append((entry.get("uuid"), project / raw))

    deps = manifest.get("deps")
    if isinstance(deps, dict):
        for name, entries in deps.items():
            entries = entries if isinstance(entries, list) else [entries]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if "path" in entry:
                    add(name, entry)
                elif entry.get("dev") is True:
                    invalid("Julia developed dependency requires a path")
    packages = manifest.get("Package")
    if isinstance(packages, list):
        for entry in packages:
            if not isinstance(entry, dict) or "path" not in entry:
                continue
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                invalid("Julia manifest package requires a name")
                continue
            add(name, entry)
    return paths


def _bound_path_dependencies(
    paths: dict[str, list[tuple[Any, Path]]],
) -> dict[str, str | dict[str, str]]:
    bound: dict[str, str | dict[str, str]] = {}
    for name, entries in sorted(paths.items()):
        if len(entries) == 1:
            bound[name] = _path_dependency_digest(entries[0][1])
            continue
        targets: dict[str, Path] = {}
        for uuid, target in entries:
            if not isinstance(uuid, str):
                raise ValueError(f"Julia path dependencies named {name} require UUIDs")
            try:
                key = str(UUID(uuid))
            except ValueError as exc:
                raise ValueError(f"Julia path dependency {name} has an invalid UUID") from exc
            if key in targets:
                raise ValueError(f"Julia path dependencies named {name} repeat UUID {key}")
            targets[key] = target
        bound[name] = {
            key: _path_dependency_digest(target) for key, target in targets.items()
        }
    return bound


def _read_julia_manifest(project: Path) -> tuple[bytes, dict]:
    manifest_file = project / _JULIA_VERSIONED_MANIFEST
    if not manifest_file.is_file():
        manifest_file = project / "Manifest.toml"
        if not manifest_file.is_file():
            raise FileNotFoundError("Julia project manifest is absent")
    raw = manifest_file.read_bytes()
    try:
        return raw, tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError("Julia manifest is invalid") from exc


def _path_uses_symlink(path: Path, link: os.stat_result) -> bool:
    pending = [path]
    visited: set[Path] = set()
    while pending:
        path = pending.pop()
        for component in (path, *path.parents):
            try:
                info = component.lstat()
                if not stat.S_ISLNK(info.st_mode):
                    continue
                if os.path.samestat(info, link):
                    return True
                entry = component.parent.resolve() / component.name
                if entry not in visited:
                    visited.add(entry)
                    pending.append(entry.parent / entry.readlink())
            except (OSError, RuntimeError, ValueError):
                continue
    return False


def julia_dependency_contains(project: Path, destination: Path) -> bool:
    """Guard the Julia 1.13 manifest slot and the selected path dependency trees."""
    resolved = destination.resolve()
    output_entry = destination.parent.resolve() / destination.name
    versioned_manifest = project / _JULIA_VERSIONED_MANIFEST
    # Creating a receipt here would shadow the unversioned manifest.
    if resolved == versioned_manifest.resolve():
        return True
    try:
        if resolved.samefile(versioned_manifest):
            return True
    except OSError:
        pass
    # An absent slot has no inode with which to recognize case aliases.
    if (
        output_entry.name.casefold() == versioned_manifest.name.casefold()
        and not versioned_manifest.exists()
    ):
        project_root = project.resolve()
        if output_entry.parent == project_root:
            return True
        try:
            if output_entry.parent.samefile(project_root):
                return True
        except OSError:
            pass

    # Atomic replacement can sever an intermediate directory symlink even
    # when the selected manifest does not declare any path dependencies.
    try:
        output_info = output_entry.lstat()
    except OSError:
        output_info = None
    if output_info is not None and not stat.S_ISLNK(output_info.st_mode):
        output_info = None
    if output_info is not None:
        selected = versioned_manifest if versioned_manifest.is_file() else project / "Manifest.toml"
        if _path_uses_symlink(selected, output_info):
            return True

    try:
        _, manifest = _read_julia_manifest(project)
    except (OSError, ValueError):
        # With no readable path declarations, run reports the manifest error.
        return False
    # An invalid declaration must not unprotect other inputs.
    dependencies = _julia_dependency_paths(manifest, project, strict=False)
    if not dependencies:
        return False

    outputs = {output_entry, resolved}
    output_ids = set()
    for output in outputs:
        for path in (output, *output.parents):
            try:
                info = path.stat()
            except OSError:
                continue
            output_ids.add((info.st_dev, info.st_ino))

    pending = [path for entries in dependencies.values() for _, path in entries]
    visited: set[Path] = set()
    while pending:
        path = pending.pop()
        # Resolving first loses links traversed to reach the dependency.
        if output_info is not None and _path_uses_symlink(path, output_info):
            return True
        try:
            root = path.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if root in visited:
            continue
        if any(output.is_relative_to(root) for output in outputs):
            return True
        try:
            info = root.stat()
        except OSError:
            visited.add(root)
            continue
        # File identity also covers case-insensitive filesystem aliases.
        if (info.st_dev, info.st_ino) in output_ids:
            return True
        if not stat.S_ISDIR(info.st_mode):
            visited.add(root)
            continue
        for directory, subdirs, filenames in root.walk():
            if directory in visited:
                subdirs.clear()
                continue
            visited.add(directory)
            for name in filenames:
                entry = directory / name
                if entry.is_symlink():
                    pending.append(entry)
    return False


def julia_project_identity(project: Path) -> dict:
    project_file = project / "Project.toml"
    if not project_file.is_file():
        raise FileNotFoundError("Julia project is absent")
    manifest_raw, manifest = _read_julia_manifest(project)
    result = {
        "project_sha256": digest(project_file.read_bytes()),
        "manifest_sha256": digest(manifest_raw),
    }
    dependencies = _bound_path_dependencies(_julia_dependency_paths(manifest, project))
    if dependencies:
        result["path_dependencies"] = dependencies
    return result


_CLEANUP_GRACE = 2.0


def _process_table() -> dict[int, int]:
    table: dict[int, int] = {}
    proc = Path("/proc")
    if proc.is_dir():
        try:
            entries = list(proc.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_bytes().decode("utf-8", "replace")
            except OSError:
                continue
            fields = stat.rsplit(")", 1)[-1].split()
            if len(fields) >= 2:
                try:
                    table[int(entry.name)] = int(fields[1])
                except ValueError:
                    continue
        if table:
            return table
    try:
        completed = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=False,
            timeout=_CLEANUP_GRACE,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            table[int(parts[0])] = int(parts[1])
        except ValueError:
            continue
    return table


def _descendants(root_pid: int) -> list[int]:
    table = _process_table()
    children: dict[int, list[int]] = {}
    for pid, parent in table.items():
        children.setdefault(parent, []).append(pid)
    found: list[int] = []
    seen: set[int] = set()
    stack = list(children.get(root_pid, []))
    while stack:
        pid = stack.pop()
        if pid == root_pid or pid in seen:
            continue
        seen.add(pid)
        found.append(pid)
        stack.extend(children.get(pid, []))
    return found


def _signal_process_tree(process: subprocess.Popen, posix: bool) -> None:
    if posix:
        descendants = _descendants(process.pid)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        for pid in descendants:
            try:
                pgid = os.getpgid(pid)
            except OSError:
                pgid = None
            if pgid == pid:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            process.kill()
        except OSError:
            pass
    else:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=_CLEANUP_GRACE,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            process.kill()
        except OSError:
            pass


def _close_streams(process: subprocess.Popen) -> None:
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _terminate(process: subprocess.Popen, posix: bool) -> None:
    _signal_process_tree(process, posix)
    _close_streams(process)
    try:
        process.wait(timeout=_CLEANUP_GRACE)
    except subprocess.TimeoutExpired:
        pass


def invoke(
    command: list[str], payload: str, env: dict, timeout: float
) -> subprocess.CompletedProcess:
    # Julia can start its own precompile helpers. Keep them inside the same deadline.
    posix = os.name == "posix"
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        start_new_session=posix,
    )
    try:
        output, errors = process.communicate(payload, timeout=timeout)
    except BaseException:
        _terminate(process, posix)
        raise
    _close_streams(process)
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
    env = worker_environment(backend)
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
    else:
        project = julia_project or BACKENDS
        try:
            receipt.update(julia_project_identity(project))
        except FileNotFoundError as exc:
            return {**receipt, "status": "unavailable", "detail": str(exc)}
        except (OSError, ValueError) as exc:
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
        if not _json_equal(passed.get(key), value):
            raise ValueError(
                f"receipt differs from current inputs or implementation at {key}"
            )
    controlled = planned["schema"] == "gnn-execution-receipt/v2"
    comparator = compare_steps if controlled else compare
    field = "posteriors" if controlled else "posterior"
    _, error = comparator(planned, passed.get(field))
    if not _json_equal(passed.get("max_abs_error"), error):
        raise ValueError("reported numerical error differs from the verified error")
    validate_runtime(planned["backend"], passed.get("runtime"))
    if planned["backend"] == "rxinfer":
        try:
            identity = julia_project_identity(julia_project or BACKENDS)
        except OSError as exc:
            raise ValueError(str(exc)) from exc
        if (
            "project_sha256" not in identity
            or "manifest_sha256" not in identity
            or any(
                passed.get(key) != identity.get(key)
                for key in ("project_sha256", "manifest_sha256")
            )
            or passed.get("path_dependencies") != identity.get("path_dependencies")
        ):
            raise ValueError(
                "Julia project or manifest differs from the native receipt"
            )
    if output_digest(passed[field], passed["runtime"], field=field) != passed.get(
        "output_sha256"
    ):
        raise ValueError("native output digest differs from receipt")
