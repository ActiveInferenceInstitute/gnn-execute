import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

from gnn_execute.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _qualify():
    path = ROOT / "examples" / "qualify.py"
    spec = importlib.util.spec_from_file_location("qualify", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecordDigestTest(unittest.TestCase):
    def test_raw_hex_digest_is_a_usage_error(self):
        argv = [
            "plan",
            "record.json",
            "--source",
            "model.md",
            "--backend",
            "pymdp",
            "--observation",
            "0",
            "--record-sha256",
            "a" * 64,
        ]
        with self.assertRaises(SystemExit) as raised:
            main(argv)
        self.assertEqual(raised.exception.code, 2)


class QualifyResultTest(unittest.TestCase):
    def test_reports_stderr_when_the_child_prints_no_json(self):
        qualify = _qualify()
        proc = SimpleNamespace(returncode=1, stdout="", stderr="Traceback: boom")
        with self.assertRaises(SystemExit) as raised:
            qualify._result("simple_mdp", proc)
        self.assertIn("exit 1", str(raised.exception))
        self.assertIn("Traceback: boom", str(raised.exception))

    def test_reports_status_and_output_for_invalid_json(self):
        qualify = _qualify()
        proc = SimpleNamespace(returncode=0, stdout="not json", stderr="")
        with self.assertRaises(SystemExit) as raised:
            qualify._result("simple_mdp", proc)
        self.assertIn("invalid JSON", str(raised.exception))

    def test_parses_a_json_result(self):
        qualify = _qualify()
        proc = SimpleNamespace(returncode=0, stdout='{"status": "passed"}', stderr="")
        self.assertEqual(qualify._result("simple_mdp", proc)["status"], "passed")
