"""End-to-end admission and execution of an actual reader-produced record."""

import hashlib
import json
import math
import shutil
import sys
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
            ("development", "mechanism", "stress"), (-0.5, 0.5, 1.5), strict=True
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

    def bind_operator(self, source, settings=None):
        binding = json.loads(self.binding.read_bytes())
        inputs = [("operator", self.folder / "operators.py", source.encode())]
        if settings is not None:
            inputs.append(
                ("settings", self.root / "settings/sensor.json", encode(settings))
            )
        for name, path, data in inputs:
            path.write_bytes(data)
            binding["files"][name] = hashlib.sha256(data).hexdigest()
        binding["allocation"] = dict(development=[0, 2], mechanism=[2, 2], stress=[2, 2])
        self.binding.write_bytes(encode(binding))

    def test_operator_settings_must_match_canonical_numbers(self):
        settings = dict(
            development={"offset": 0.0},
            mechanism={"offset": -0.0},
            stress={"offset": 0},
        )
        source = (
            (self.folder / "operators.py").read_text()
            + f"\nSPEC['settings'] = {settings!r}\n"
            + """
from math import copysign

def observe(bit, parameters):
    return copysign(1, parameters["offset"])

def score(bit, prediction, parameters):
    return {"score": prediction, "recovery": 0}
"""
        )
        self.bind_operator(source, settings)
        self.invoke("plan")
        run = self.invoke("run")
        previous = self.receipt.read_bytes()
        phases = json.loads(previous)["phases"]
        self.assertEqual(phases["development"]["summary"]["delta"], 1)
        self.assertEqual(phases["mechanism"]["summary"]["delta"], -1)
        for stage in ("quick", "verify"):
            self.assertEqual(self.invoke(stage)["sha256"], run["sha256"])

        for key, declared in (
            ("settings", settings | {"development": {"offset": -0.0}}),
            ("settings", settings | {"mechanism": {"offset": 0.0}}),
            ("settings", settings | {"stress": {"offset": 0.0}}),
            ("settings", settings | {"stress": {"offset": False}}),
            ("parameters", {"offset": 0.0}),
        ):
            with self.subTest(key=key, declared=repr(declared)):
                self.bind_operator(
                    source
                    + f"\nSPEC[{key!r}] = {declared!r}\n"
                    + """
def generate(seed, parameters):
    raise AssertionError("disagreement must be refused before generating a world")
"""
                )
                for stage in ("run", "quick", "verify"):
                    error = self.invoke(stage, success=False)
                    self.assertIn("operator/graph disagreement", error)
                self.assertEqual(self.receipt.read_bytes(), previous)

    def test_duplicate_effective_settings_refused_before_import(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        self.bind_operator(
            'raise AssertionError("duplicate settings must be refused before import")',
            dict(development={}, mechanism={"offset": 0}, stress={"offset": 2}),
        )
        for stage in ("plan", "run", "quick", "verify"):
            with self.subTest(stage=stage):
                self.assertIn("duplicate scenario", self.invoke(stage, success=False))
        self.assertEqual(self.receipt.read_bytes(), previous)

    def test_standard_error_overflow_boundary(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        source = (self.folder / "operators.py").read_text()
        maximum = sys.float_info.max
        half_ulp = math.ulp(maximum) / 2
        for low, high, expected in (
            (-1.5e308, 1.5e308, None),
            (-math.nextafter(half_ulp, math.inf), maximum, None),
            (-half_ulp, maximum, None),
            (-math.nextafter(half_ulp, 0.0), maximum, maximum),
        ):
            with self.subTest(low=low, high=high):
                self.bind_operator(
                    source
                    + f"""
def decide(reading, parameters, arm):
    return arm

def score(bit, arm, parameters):
    positive = (arm == "use_reading") == bool(bit)
    return {{"score": {high!r} if positive else {low!r}, "recovery": 0}}
"""
                )
                if expected is None:
                    error = self.invoke("run", success=False)
                    self.assertIn(
                        "paired standard error exceeds finite float range", error
                    )
                    self.assertEqual(self.receipt.read_bytes(), previous)
                else:
                    self.invoke("run")
                    result = json.loads(self.receipt.read_bytes())
                    self.assertEqual(
                        result["phases"]["development"]["summary"]["se"], expected
                    )

    def test_refuses_oversized_integral_contrast_without_publishing(self):
        source = (self.folder / "operators.py").read_text()
        digits = min(4300, sys.get_int_max_str_digits() or 4300)

        def bind_scores(adjustment):
            self.bind_operator(
                source
                + f"""
def decide(reading, parameters, arm):
    return arm

def score(bit, arm, parameters):
    half = 5 * 10**{digits - 1}
    return {{"score": half + ({adjustment}) if arm == "use_reading" else -half,
             "recovery": 0}}
"""
            )

        bind_scores(-1)
        run = self.invoke("run")
        previous = self.receipt.read_bytes()
        for stage in ("quick", "verify"):
            self.assertEqual(self.invoke(stage)["sha256"], run["sha256"])

        bind_scores(0)
        message = f"paired contrast exceeds the {digits}-digit JSON integer limit"
        for stage in ("run", "verify"):
            with self.subTest(stage=stage):
                self.assertIn(message, self.invoke(stage, success=False))
                self.assertEqual(self.receipt.read_bytes(), previous)

        # Keep the recorded rows in sync with the operator so quick reaches the summary.
        replay = json.loads(previous)
        for phase in replay["phases"].values():
            for row in phase["rows"]:
                row["arms"]["use_reading"]["score"] += 1
        data = encode(replay)
        candidate = self.receipt.with_name("oversized.json")
        candidate.write_bytes(data)
        self.assertIn(
            message, self.invoke("quick", "--receipt", str(candidate), success=False)
        )
        self.assertEqual(candidate.read_bytes(), data)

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

    def test_refuses_malformed_and_failing_operators(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        self.bind_operator("def broken(:\n")
        for stage in ("run", "quick", "verify"):
            with self.subTest(stage=stage, operator="syntax"):
                error = self.invoke(stage, success=False)
                self.assertIn("study refused:", error)
                self.assertIn("syntax", error.lower())
        self.assertEqual(self.receipt.read_bytes(), previous)
        self.bind_operator('raise RuntimeError("operator failure")\n')
        for stage in ("run", "quick", "verify"):
            with self.subTest(stage=stage, operator="runtime"):
                error = self.invoke(stage, success=False)
                self.assertIn("operator failure", error)
        self.assertEqual(self.receipt.read_bytes(), previous)

    def test_refuses_recursively_nested_receipt_json(self):
        self.invoke("run")
        candidate = self.receipt.with_name("deep.json")
        data = b"[" * 5000 + b"]" * 5000
        candidate.write_bytes(data)
        error = self.invoke("quick", "--receipt", str(candidate), success=False)
        self.assertIn("study refused:", error)
        self.assertEqual(candidate.read_bytes(), data)

    def test_refuses_operator_import_and_stop_iteration(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        self.bind_operator("import gnn_execute_missing_dependency\n")
        for stage in ("run", "quick", "verify"):
            with self.subTest(stage=stage, operator="import"):
                error = self.invoke(stage, success=False)
                self.assertIn("study refused:", error)
                self.assertIn("gnn_execute_missing_dependency", error)
        self.assertEqual(self.receipt.read_bytes(), previous)
        self.bind_operator("next(iter(()))\n")
        for stage in ("run", "quick", "verify"):
            with self.subTest(stage=stage, operator="stop-iteration"):
                error = self.invoke(stage, success=False)
                self.assertIn("study refused:", error)
        self.assertEqual(self.receipt.read_bytes(), previous)
