"""Command-line interface. Native runtime paths and emitted receipt paths are explicit."""

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from .execution import (
    BACKENDS,
    CONTROLLED_WORKERS,
    WORKERS,
    julia_dependency_contains,
    plan,
    run,
    verify,
)
from .jsonio import loads

CODES = {"planned": 0, "passed": 0, "refused": 2, "unavailable": 3, "failed": 4}


def _aliases(dest: Path, protected: list[Path]) -> bool:
    resolved = dest.resolve()
    for source in protected:
        if resolved == source.resolve():
            return True
        try:
            if dest.exists() and source.exists() and dest.samefile(source):
                return True
        except OSError:
            continue
    return False


def _protected_inputs(args: argparse.Namespace) -> list[Path]:
    protected = [args.record, args.source]
    if args.catalog is not None:
        protected.append(args.catalog)
    project = args.julia_project
    if project is None and args.backend == "rxinfer":
        project = BACKENDS
    if project is not None:
        protected.extend((project / "Project.toml", project / "Manifest.toml"))
    workers = CONTROLLED_WORKERS if args.observations is not None else WORKERS
    protected.append(workers[args.backend])
    return protected


def _check_receipt_path(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if _aliases(args.receipt, _protected_inputs(args)):
        parser.error(
            "choose a receipt path distinct from the model, source, catalog, "
            "Julia project and worker inputs"
        )
    if (
        args.command != "verify"
        and args.backend == "rxinfer"
        and julia_dependency_contains(args.julia_project or BACKENDS, args.receipt)
    ):
        parser.error("choose a receipt path outside Julia path dependencies")


def write_receipt(target: Path, data: str) -> None:
    # Replace only after the receipt has been fully written in the same directory.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    ) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else argv
    if args_in[:1] == ["study"]:
        from .study import main as study

        return study(args_in[1:])
    parser = argparse.ArgumentParser(
        description="Admit or execute a native categorical state update or controlled filter."
    )
    parser.add_argument("command", choices=["plan", "run", "verify"])
    parser.add_argument("record", type=Path, help="GNN model record JSON")
    parser.add_argument(
        "--source", type=Path, required=True, help="source bytes bound by the record"
    )
    parser.add_argument("--backend", choices=WORKERS, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--observation", type=int, help="zero-based single observation index"
    )
    selection.add_argument(
        "--observations", type=int, nargs=2, metavar=("FIRST", "SECOND"),
        help="two zero-based observation indices for controlled filtering",
    )
    parser.add_argument(
        "--actions", type=int, nargs=1, metavar="ACTION",
        help="one zero-based action index for the transition between observations",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        help="bind the inputs to the single-observation catalog or controlled reference",
    )
    parser.add_argument(
        "--record-sha256",
        help="expected digest of the exact record, with sha256: prefix",
    )
    parser.add_argument(
        "--runtime", help="native executable (Python interpreter or Julia)"
    )
    parser.add_argument(
        "--julia-project", type=Path, help="provisioned RxInfer project directory"
    )
    parser.add_argument(
        "--timeout", type=float, default=600, help="native deadline in seconds"
    )
    parser.add_argument(
        "--receipt", type=Path, help="output for plan/run, input for verify"
    )
    args = parser.parse_args(argv)
    if (args.observations is not None) != (args.actions is not None):
        parser.error("--observations and --actions must be used together")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout requires positive finite seconds")
    if args.record_sha256 is not None and not re.fullmatch(
        r"sha256:[0-9a-f]{64}", args.record_sha256
    ):
        parser.error("--record-sha256 requires sha256:<64 lowercase hex digits>")
    if args.receipt:
        _check_receipt_path(args, parser)
    receipt, problem = plan(
        args.record,
        args.source,
        args.backend,
        args.observation,
        args.record_sha256,
        args.catalog,
        observations=args.observations,
        actions=args.actions,
    )
    if args.command == "verify":
        if not args.receipt:
            parser.error("verify requires --receipt")
        try:
            verify(loads(args.receipt.read_bytes()), receipt, args.julia_project)
        except (OSError, ValueError, RecursionError) as exc:
            print(f"verification failed: {exc}", file=sys.stderr)
            return 4
        print("Receipt matches the model, worker and reference posterior.")
        return 0
    if args.command == "run" and problem is not None:
        receipt = run(receipt, problem, args.runtime, args.julia_project, args.timeout)
        if args.receipt:
            _check_receipt_path(args, parser)
    encoded = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.receipt:
        try:
            write_receipt(args.receipt, encoded)
        except OSError as exc:
            print(f"cannot write receipt: {exc}", file=sys.stderr)
            return 4
    sys.stdout.write(encoded)
    return CODES[receipt["status"]]
