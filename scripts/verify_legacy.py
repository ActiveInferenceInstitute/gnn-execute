"""Verify the eight frozen v1 study receipts using the original wheels."""

import json
from importlib.metadata import version
from importlib.resources import as_file, files
from pathlib import Path

from gnn_execute.execution import plan, verify

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "two-state-bistable": 0,
    "simple-mdp": 2,
    "factorized-posterior": 0,
    "asymmetric-observation": 0,
}


def check():
    for package in ("gnn-models", "gnn-execute"):
        if version(package) != "0.1.0":
            raise ValueError(f"Install the archived {package} 0.1.0 wheel")
    data = files("gnn_models").joinpath("data")
    with as_file(data) as root:
        for backend in ("pymdp", "rxinfer"):
            for case, observation in CASES.items():
                if case == "asymmetric-observation":
                    model = ROOT / "examples" / "asymmetric_observation"
                    source, record = model.with_suffix(".gnn.md"), model.with_suffix(".record.json")
                    catalog = None
                else:
                    name = case.replace("-", "_")
                    source = root / "models" / f"{name}.md"
                    record = root / "records" / f"{name}.json"
                    catalog = root / "catalog.json"
                receipt = json.loads(
                    (ROOT / "evidence" / f"{backend}-{case}.json").read_bytes()
                )
                planned, _ = plan(record, source, backend, observation, catalog=catalog)
                if case == "factorized-posterior":
                    if planned["status"] != "refused" or planned != receipt:
                        raise ValueError(f"{backend} did not reproduce the exact refusal")
                else:
                    verify(receipt, planned)
    print("Verified six archived passes and exactly reproduced two archived refusals.")


if __name__ == "__main__":
    check()
