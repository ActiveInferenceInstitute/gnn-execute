"""End-to-end admission and execution of an actual reader-produced record."""

import hashlib
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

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

    def test_receipt_cannot_replace_inputs(self):
        self.invoke("run")
        paths = [
            self.binding,
            self.folder / "operators.py",
            self.folder / "model.gnn.md",
            self.folder / "model.record.json",
            self.root / "settings/sensor.json",
        ]
        before = {p: p.read_bytes() for p in paths + [self.receipt]}
        hard = self.root / "hard"
        hard.hardlink_to(self.binding)
        link = self.root / "soft"
        link.symlink_to(self.binding)
        parent = self.root / "alternative"
        parent.symlink_to(self.folder, target_is_directory=True)
        with patch("gnn_execute.study.load_operator") as load:
            for dest in paths + [hard, link, parent / "binding.json"]:
                with self.subTest(dest=dest):
                    self.invoke("run", "--receipt", str(dest), success=False)
            load.assert_not_called()
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_reports_verified_bytes_during_replacement(self):
        from gnn_execute.study import execute

        def replace(*args):
            self.receipt.write_bytes(b"later writer")
            return execute(*args)

        for stage in ("quick", "verify"):
            original = self.invoke("run")["sha256"]
            with patch("gnn_execute.study.execute", replace):
                self.assertEqual(self.invoke(stage)["sha256"], original)
            self.assertEqual(self.receipt.read_bytes(), b"later writer")

    def test_operator_diagnostics(self):
        op = self.folder / "operators.py"
        op.write_text(op.read_text() + '\nprint("loading")\n')
        binding = json.loads(self.binding.read_bytes())
        binding["files"]["operator"] = hashlib.sha256(op.read_bytes()).hexdigest()
        self.binding.write_bytes(encode(binding))
        for stage in ("run", "quick", "verify"):
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main(["study", stage, "sensor", "--root", str(self.root)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue())["command"], stage)
            self.assertEqual(err.getvalue().strip(), "loading")

    def test_refuse_stale_operators(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        (self.folder / "operators.py").write_text('raise AssertionError("stale")')
        for stage in ("plan", "run", "verify", "quick"):
            self.invoke(stage, success=False)
        self.assertEqual(self.receipt.read_bytes(), previous)
