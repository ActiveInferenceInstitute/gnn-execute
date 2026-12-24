"""End-to-end admission and execution of an actual reader-produced record."""

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from gnn_execute import cli, study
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

    def test_refuses_receipt_over_each_bound_input_before_import(self):
        self.bind_operator(
            'raise AssertionError("a receipt alias must be refused before import")'
        )
        paths = (
            self.folder / "model.gnn.md",
            self.folder / "model.record.json",
            self.folder / "operators.py",
            self.root / "settings/sensor.json",
            self.binding,
        )
        original = {path: path.read_bytes() for path in paths}
        for target in paths:
            with self.subTest(target=target.name):
                error = self.invoke("run", "--receipt", str(target), success=False)
                self.assertIn("distinct from the bound study inputs", error)
                self.assertEqual({path: path.read_bytes() for path in paths}, original)
        self.invoke("plan")

    def test_refuses_receipt_path_aliases(self):
        original = self.binding.read_bytes()
        directory = self.root / "link-dir"
        directory.symlink_to(self.folder, target_is_directory=True)
        leaf = self.root / "link-file.json"
        leaf.symlink_to(self.binding)
        hard = self.root / "hard-link.json"
        hard.hardlink_to(self.binding)
        for target in (self.folder / ".." / "sensor/binding.json",
                       directory / "binding.json", leaf, hard):
            with self.subTest(target=target):
                error = self.invoke("run", "--receipt", str(target), success=False)
                self.assertIn("distinct from the bound study inputs", error)
                self.assertTrue(target.samefile(self.binding))
                self.assertEqual(self.binding.read_bytes(), original)

    def test_receipt_case_alias_follows_filesystem(self):
        original = self.binding.read_bytes()
        target = self.binding.with_name("BINDING.JSON")
        if target.exists():
            self.assertTrue(target.samefile(self.binding))
            error = self.invoke("run", "--receipt", str(target), success=False)
            self.assertIn("distinct from the bound study inputs", error)
        else:
            result = self.invoke("run", "--receipt", str(target))
            self.assertEqual(result["sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(self.binding.read_bytes(), original)

    def test_refuses_default_receipt_aliased_to_settings(self):
        settings = self.root / "settings/sensor.json"
        original = settings.read_bytes()
        self.receipt.parent.symlink_to(settings.parent, target_is_directory=True)
        error = self.invoke("run", success=False)
        self.assertIn("distinct from the bound study inputs", error)
        self.assertEqual(settings.read_bytes(), original)

    def test_refuses_default_receipt_with_dangling_parent(self):
        target = self.root.with_name("missing-evidence")
        self.receipt.parent.symlink_to(target, target_is_directory=True)
        self.invoke("run", success=False)
        self.assertTrue(self.receipt.parent.is_symlink())
        self.assertFalse(target.exists())
        self.assertFalse(self.receipt.exists())

    def test_refuses_explicit_receipt_through_missing_parent(self):
        missing = self.root / "missing"
        receipt = self.root / "receipt.json"
        self.invoke(
            "run", "--receipt", str(missing / ".." / receipt.name), success=False
        )
        self.assertFalse(missing.exists())
        self.assertFalse(receipt.exists())

    def test_run_keeps_receipt_parent_when_operator_import_retargets_it(self):
        parent = self.root / "safe-receipts"
        redirected = self.root / "unrelated-receipts"
        parent.mkdir()
        redirected.mkdir()
        alias = self.receipt.parent
        alias.symlink_to(parent, target_is_directory=True)
        unrelated = redirected / self.receipt.name
        original = b'{"unrelated":true}\n'
        unrelated.write_bytes(original)
        self.bind_operator(
            (self.folder / "operators.py").read_text()
            + f"""
from pathlib import Path

alias = Path({str(alias)!r})
alias.unlink()
alias.symlink_to({str(redirected)!r}, target_is_directory=True)
"""
        )

        result = self.invoke("run")
        self.assertTrue(alias.samefile(redirected))
        self.assertEqual(unrelated.read_bytes(), original)
        data = (parent / self.receipt.name).read_bytes()
        self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())

    def test_run_keeps_validated_receipt_parent(self):
        settings = self.root / "settings/sensor.json"
        original = settings.read_bytes()
        parent = self.root / "safe-receipts"
        parent.mkdir()
        alias = self.receipt.parent
        alias.symlink_to(parent, target_is_directory=True)
        sentinel = self.root / "original-leaf-target.json"
        sentinel.write_bytes(b"{}\n")
        dest = parent / self.receipt.name
        dest.symlink_to(sentinel)
        execute = study.execute

        def execute_then_retarget(*args):
            alias.unlink()
            alias.symlink_to(settings.parent, target_is_directory=True)
            return execute(*args)

        with patch.object(study, "execute", execute_then_retarget):
            result = self.invoke("run")
        self.assertTrue(self.receipt.samefile(settings))
        self.assertEqual(settings.read_bytes(), original)
        self.assertEqual(sentinel.read_bytes(), b"{}\n")
        self.assertFalse(dest.is_symlink())
        self.assertEqual(
            result["sha256"], hashlib.sha256(dest.read_bytes()).hexdigest()
        )

    @unittest.skipUnless(
        hasattr(os, "O_SEARCH") or hasattr(os, "O_PATH"),
        "search-only directory descriptors are unavailable",
    )
    def test_run_without_receipt_directory_read_permission(self):
        parent = self.root / "write-search"
        parent.mkdir()
        target = parent / self.receipt.name
        target.write_bytes(b"{}\n")
        parent.chmod(0o300)
        self.addCleanup(parent.chmod, 0o700)
        if os.access(parent, os.R_OK):
            self.skipTest("directory read restrictions do not apply to this user")

        result = self.invoke("run", "--receipt", str(target))
        self.assertEqual(result["sha256"], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(self.invoke("verify", "--receipt", str(target)), {
            "study": result["study"],
            "command": "verify",
            "sha256": result["sha256"],
        })

    def test_run_keeps_validated_directory_after_rename(self):
        settings = self.root / "settings/sensor.json"
        original = settings.read_bytes()
        parent = self.root / "safe-receipts"
        moved = self.root / "moved-receipts"
        parent.mkdir()
        (parent / self.receipt.name).write_bytes(b"{}\n")
        alias = self.receipt.parent
        alias.symlink_to(parent, target_is_directory=True)
        execute = study.execute

        def execute_then_move(*args):
            parent.rename(moved)
            alias.unlink()
            alias.symlink_to(moved, target_is_directory=True)
            parent.symlink_to(settings.parent, target_is_directory=True)
            return execute(*args)

        with patch.object(study, "execute", execute_then_move):
            result = self.invoke("run")
        self.assertEqual(settings.read_bytes(), original)
        moved_receipt = moved / self.receipt.name
        self.assertEqual(
            result["sha256"], hashlib.sha256(moved_receipt.read_bytes()).hexdigest()
        )

    def test_refuses_receipt_that_becomes_admitted_settings_backup(self):
        settings = self.root / "settings/sensor.json"
        original = settings.read_bytes()
        replacement = encode(
            dict(development={}, mechanism={"offset": 3}, stress={"offset": 4})
        )
        self.bind_operator(
            (self.folder / "operators.py").read_text()
            + f"""
from pathlib import Path

original_generate = generate

def generate(seed, parameters):
    settings = Path({str(settings)!r})
    receipt = Path({str(self.receipt)!r})
    if not receipt.exists():
        settings.rename(receipt)
        settings.write_bytes({replacement!r})
    return original_generate(seed, parameters)
"""
        )

        error = self.invoke("run", success=False)
        self.assertIn("distinct from the bound study inputs", error)
        self.assertEqual(self.receipt.read_bytes(), original)
        self.assertEqual(settings.read_bytes(), replacement)
        self.assertFalse(self.receipt.samefile(settings))
        self.assertEqual(set(self.receipt.parent.iterdir()), {self.receipt})

    def test_refuses_pinned_parent_that_becomes_bound_before_replacement(self):
        settings = self.root / "settings/sensor.json"
        original = settings.read_bytes()
        replacement = b"{}\n"
        held = self.root / "held"
        sync = os.fsync

        def sync_then_move_settings(fd):
            sync(fd)
            settings.parent.rename(held)
            self.receipt.parent.rename(settings.parent)
            self.receipt.parent.mkdir()
            settings.write_bytes(replacement)

        with patch.object(cli.os, "fsync", sync_then_move_settings):
            error = self.invoke("run", success=False)
        self.assertIn("distinct from the bound study inputs", error)
        self.assertEqual((held / settings.name).read_bytes(), original)
        self.assertEqual(settings.read_bytes(), replacement)
        self.assertEqual(set(settings.parent.iterdir()), {settings})
        self.assertFalse(self.receipt.exists())

    def test_refuses_vacant_bound_path_after_pinned_parent_moves(self):
        settings = self.root / "settings/sensor.json"
        original = settings.read_bytes()
        held = self.root / "held"
        self.bind_operator(
            (self.folder / "operators.py").read_text()
            + f"""
from pathlib import Path

Path({str(settings.parent)!r}).rename({str(held)!r})
Path({str(self.receipt.parent)!r}).rename({str(settings.parent)!r})
"""
        )

        error = self.invoke("run", success=False)
        self.assertIn("distinct from the bound study inputs", error)
        self.assertEqual((held / settings.name).read_bytes(), original)
        self.assertEqual(list(settings.parent.iterdir()), [])

    def test_refuses_vacant_receipt_when_a_bound_input_disappears(self):
        settings = self.root / "settings/sensor.json"
        held = self.root / "held.json"
        original = settings.read_bytes()
        self.bind_operator(
            (self.folder / "operators.py").read_text()
            + f"""
from pathlib import Path

Path({str(settings)!r}).rename({str(held)!r})
"""
        )

        error = self.invoke("run", success=False)
        self.assertIn(str(settings.resolve()), error)
        self.assertEqual(held.read_bytes(), original)
        self.assertEqual(list(self.receipt.parent.iterdir()), [])

    def test_failed_receipt_write_keeps_previous_file(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        with patch.object(cli.os, "fsync", side_effect=OSError("sync failed")):
            error = self.invoke("run", success=False)
        self.assertIn("sync failed", error)
        self.assertEqual(self.receipt.read_bytes(), previous)
        self.assertEqual(set(self.receipt.parent.iterdir()), {self.receipt})

    def test_run_reports_bytes_written_before_replacement(self):
        write = cli.write_receipt
        written = self.root / "written.json"
        replacement = self.root / "replacement.json"
        replacement.write_bytes(b"{}\n")

        def write_then_replace(path, data, **kwargs):
            write(path, data, **kwargs)
            shutil.copyfile(self.receipt, written)
            replacement.replace(self.receipt)

        with patch.object(cli, "write_receipt", write_then_replace):
            result = self.invoke("run")
        data = written.read_bytes()
        self.assertEqual(data, encode(json.loads(data)))
        self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(self.receipt.read_bytes(), b"{}\n")

    def test_replay_reports_bytes_checked_before_replacement(self):
        self.invoke("run")
        data = self.receipt.read_bytes()
        expected = hashlib.sha256(data).hexdigest()
        execute = study.execute
        replacement = self.root / "replacement.json"

        def execute_then_replace(*args):
            result = execute(*args)
            replacement.replace(self.receipt)
            return result

        for stage in ("quick", "verify"):
            with self.subTest(stage=stage):
                self.receipt.write_bytes(data)
                replacement.write_bytes(b"{}\n")
                with patch.object(study, "execute", execute_then_replace):
                    self.assertEqual(self.invoke(stage)["sha256"], expected)
                self.assertEqual(self.receipt.read_bytes(), b"{}\n")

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
                    self.assertIn("paired standard error exceeds finite float range", error)
                    self.assertEqual(self.receipt.read_bytes(), previous)
                else:
                    self.invoke("run")
                    result = json.loads(self.receipt.read_bytes())
                    self.assertEqual(
                        result["phases"]["development"]["summary"]["se"], expected
                    )

    def test_refuses_oversized_integral_contrast_without_publishing(self):
        self.invoke("run")
        previous = self.receipt.read_bytes()
        digits = min(4300, sys.get_int_max_str_digits() or 4300)
        self.bind_operator(
            (self.folder / "operators.py").read_text()
            + f"""
def decide(reading, parameters, arm):
    return arm

def score(bit, arm, parameters):
    magnitude = 9 * 10**{digits - 1}
    return {{"score": magnitude if arm == "use_reading" else -magnitude, "recovery": 0}}
"""
        )
        for stage in ("run", "verify"):
            with self.subTest(stage=stage):
                error = self.invoke(stage, success=False)
                self.assertIn(
                    f"paired contrast exceeds the {digits}-digit JSON integer limit",
                    error,
                )
                self.assertEqual(self.receipt.read_bytes(), previous)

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
