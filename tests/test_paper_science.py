"""Exercise the analytic contrast using the model's exact transition tensor."""

import json
import unittest
from fractions import Fraction as F
from pathlib import Path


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
