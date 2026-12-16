"""End-to-end admission and execution of an actual reader-produced record."""

import hashlib
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from gnn_execute.cli import main
from gnn_execute.study import encode


class StudyCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "study"
        fixture = Path(__file__).resolve().parents[1] / "examples/paired"
        shutil.copytree(fixture, self.root)
        self.folder = self.root / "studies/sensor"
        self.binding = self.folder / "binding.json"
        self.receipt = self.root / "evidence/sensor.json"

    def invoke(self, stage, *extra, success=True):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["study", stage, "sensor", "--root", str(self.root), *extra])
        self.assertEqual(code, 0 if success else 2, err.getvalue())
        if success:
            self.assertEqual(err.getvalue(), "")
            return json.loads(out.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertIn("study refused:", err.getvalue())
        return err.getvalue()

    def test_commands(self):
        plan = self.invoke("plan")
        self.assertEqual(plan["nodes"][-1], "error")
        self.assertFalse(self.receipt.exists())
        run = self.invoke("run")
        receipt = json.loads(self.receipt.read_bytes())
        self.assertEqual(
            run["sha256"], hashlib.sha256(self.receipt.read_bytes()).hexdigest()
        )
        self.assertEqual(
            receipt["plan_sha256"], hashlib.sha256(encode(plan)).hexdigest()
        )
        for stage in ("quick", "verify"):
            self.assertEqual(self.invoke(stage)["sha256"], run["sha256"])
        for key, expected in zip(
            ("development", "mechanism", "stress"), (-0.5, 0.5, 1.5)
        ):
            self.assertEqual(receipt["phases"][key]["summary"]["delta"], expected)

    def test_plan_only_reads(self):
        op = self.folder / "operators.py"
        op.write_text('raise AssertionError("plan must never import me")')
        self.assertIn("binding", self.invoke("plan", success=False))
        binding = json.loads(self.binding.read_text())
        binding["files"]["operator"] = hashlib.sha256(op.read_bytes()).hexdigest()
        self.binding.write_bytes(encode(binding))
        self.assertEqual(self.invoke("plan")["parameters"], {"offset": 0})

    def test_split_allocation(self):
        b = json.loads(self.binding.read_text())
        b["allocation"] = dict(development=[0, 4], mechanism=[10, 6], stress=[10, 6])
        self.binding.write_bytes(encode(b))
        self.invoke("run")
        rows = json.loads(self.receipt.read_bytes())["phases"]["stress"]["rows"]
        self.assertEqual([r["seed"] for r in rows], list(range(10, 16)))
        for phase, pair in (
            ("development", [9, 4]),
            ("development", [0, 1]),
            ("stress", [9, 6]),
            ("development", [False, 2]),
        ):
            b["allocation"][phase] = pair
            self.binding.write_bytes(encode(b))
            self.invoke("plan", success=False)
            b["allocation"] = dict(
                development=[0, 4], mechanism=[10, 6], stress=[10, 6]
            )

    def test_reject_corruption(self):
        self.invoke("run")
        receipt = json.loads(self.receipt.read_bytes())
        receipt["phases"]["mechanism"]["rows"][3]["seed"] = 5
        self.receipt.write_bytes(encode(receipt))
        for stage in ("quick", "verify"):
            self.invoke(stage, success=False)

    def test_refuse_symlink(self):
        target = self.root / "settings/sensor.json"
        other = target.rename(self.root / "outside")
        target.symlink_to(other)
        self.invoke("plan", success=False)

    def test_refuse_stale_operators(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        (self.folder / "operators.py").write_text('raise AssertionError("stale")')
        for stage in ("plan", "run", "verify", "quick"):
            self.invoke(stage, success=False)
        self.assertEqual(self.receipt.read_bytes(), previous)
