"""Check the paper's analytic values against the exact reference and receipts."""

import json
import unittest
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ControlledContrast(unittest.TestCase):
    def test_sign_and_crossing(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "examples/controlled_observation.reference.json"
        )
        model = json.loads(path.read_text())
        rows = [list(map(F, row)) for row in model["A"]]
        for p in (F(0), F(1, 16), F(1, 15), F(1, 14), F(1, 4), F(1)):
            q = rows[0][0] * p / (rows[0][0] * p + rows[0][1] * (1 - p))
            r, s = [
                sum(w * F(model["B"][0][i][u]) for i, w in enumerate((q, 1 - q)))
                for u in (0, 1)
            ]
            for a, b in rows:
                z0, z1 = a * r + b * (1 - r), a * s + b * (1 - s)
                delta = a * r / z0 - a * s / z1
                self.assertEqual(delta, a * b * (r - s) / (z0 * z1))
                self.assertEqual(delta == 0, p == F(1, 15))
                self.assertEqual(delta > 0, p > F(1, 15))
            if p == F(1, 4):
                self.assertEqual(delta, F(385, 1872))


class PosteriorAgreementFigure(unittest.TestCase):
    CASES = {
        "two-state-bistable": {
            "model_id": "two_state_bistable",
            "observation": 0,
            "reference": [F(4, 5), F(1, 5)],
            "PyMDP": [0.8, 0.20000000000000004],
            "RxInfer": [0.8, 0.2],
            "error": {
                "PyMDP": 2.7755575615628914e-17,
                "RxInfer": 0.0,
            },
        },
        "simple-mdp": {
            "model_id": "simple_mdp",
            "observation": 2,
            "reference": [F(0), F(0), F(1), F(0)],
            "PyMDP": [
                2.220446049250317e-16,
                2.220446049250317e-16,
                0.9999999999999993,
                2.220446049250317e-16,
            ],
            "RxInfer": [
                3.999999999963999e-12,
                3.999999999963999e-12,
                0.999999999988,
                3.999999999963999e-12,
            ],
            "error": {
                "PyMDP": 6.661338147750939e-16,
                "RxInfer": 1.1999956583963467e-11,
            },
        },
    }

    def test_plotted_values_match_receipts_and_paper(self):
        evidence = ROOT / "evidence"
        for slug, expected in self.CASES.items():
            with self.subTest(model=slug):
                reference = [float(value) for value in expected["reference"]]
                receipts = []
                for engine in ("pymdp", "rxinfer"):
                    receipt = json.loads(
                        (evidence / f"{engine}-{slug}.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(receipt["schema"], "gnn-execution-receipt/v1")
                    self.assertEqual(receipt["status"], "passed")
                    self.assertEqual(receipt["backend"], engine)
                    self.assertEqual(receipt["model_id"], expected["model_id"])
                    self.assertEqual(receipt["observation"], expected["observation"])
                    self.assertEqual(receipt["expected_posterior"], reference)
                    receipts.append(receipt)
                values = {"Reference": receipts[0]["expected_posterior"]}
                for receipt in receipts:
                    label = (
                        "PyMDP" if receipt["backend"] == "pymdp" else "RxInfer"
                    )
                    values[label] = receipt["posterior"]
                self.assertEqual(values["Reference"], reference)
                self.assertEqual(values["PyMDP"], expected["PyMDP"])
                self.assertEqual(values["RxInfer"], expected["RxInfer"])
                for label, receipt in zip(
                    ("PyMDP", "RxInfer"), receipts, strict=True
                ):
                    error = max(
                        abs(observed - target)
                        for observed, target in zip(
                            values[label], values["Reference"], strict=True
                        )
                    )
                    self.assertEqual(error, expected["error"][label])
                    self.assertEqual(receipt["max_abs_error"], error)
                    self.assertLessEqual(error, receipt["tolerance"])

    def test_manuscript_evidence_list_seals_figure_and_source(self):
        lines = (
            (ROOT / "docs/manuscript/config.yaml")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        start = lines.index("evidence:") + 1
        entries = []
        for line in lines[start:]:
            if not line.startswith("  - "):
                break
            entries.append(line[4:].strip())
        for name in (
            "scripts/plot_qualification.py",
            "docs/manuscript/figures/posterior-agreement.png",
            "evidence/pymdp-two-state-bistable.json",
            "evidence/rxinfer-two-state-bistable.json",
            "evidence/pymdp-simple-mdp.json",
            "evidence/rxinfer-simple-mdp.json",
        ):
            self.assertIn(name, entries)
        for entry in entries:
            self.assertTrue((ROOT / entry).is_file(), entry)
