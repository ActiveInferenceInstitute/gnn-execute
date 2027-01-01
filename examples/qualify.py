"""Recreate evidence receipts from a local gnn-models catalog data directory."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _result(mid, proc):
    """Parse the child's JSON result, reporting its stderr and status when it did not print one."""
    if not proc.stdout.strip():
        detail = proc.stderr.strip() or "no output"
        raise SystemExit(f"{mid} produced no result (exit {proc.returncode}): {detail}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise SystemExit(
            f"{mid} produced invalid JSON (exit {proc.returncode}): {error}: {detail}"
        ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "catalog_data",
        type=Path,
        help="directory containing catalog.json, models/ and records/",
    )
    parser.add_argument("--backend", choices=["pymdp", "rxinfer"], required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = args.catalog_data / "catalog.json"
    cases = [
        ("two_state_bistable", 0, "passed"),
        ("simple_mdp", 2, "passed"),
        ("factorized_posterior", 0, "refused"),
    ]
    for mid, obs, status in cases:
        options = [
            str(args.catalog_data / "records" / f"{mid}.json"),
            "--source",
            str(args.catalog_data / "models" / f"{mid}.md"),
            "--catalog",
            str(catalog),
            "--backend",
            args.backend,
            "--observation",
            str(obs),
        ]
        receipt = args.out / f"{args.backend}-{mid.replace('_', '-')}.json"
        base = [sys.executable, "-m", "gnn_execute"]
        command = [
            *base,
            "run",
            *options,
            "--runtime",
            args.runtime,
            "--receipt",
            str(receipt),
            "--timeout",
            str(args.timeout),
        ]
        if args.julia_project:
            command.extend(["--julia-project", str(args.julia_project)])
        proc = subprocess.run(command, check=False, capture_output=True, text=True)
        actual = _result(mid, proc)
        print(mid, actual["status"], flush=True)
        if actual["status"] != status or proc.returncode != (
            0 if status == "passed" else 2
        ):
            raise SystemExit(actual.get("detail", proc.stderr) or "unexpected result")
        if status == "passed":
            verify = [*base, "verify", *options, "--receipt", str(receipt)]
            if args.julia_project:
                verify.extend(["--julia-project", str(args.julia_project)])
            subprocess.run(verify, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
