"""Exercise admission, orientation, integrity and process failures at public entry points."""

import copy
import io
import json
import os
import stat
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from gnn_execute.cli import main
from gnn_execute.execution import plan, run, verify
from gnn_execute.jsonio import loads
from gnn_execute.model import Refused, admit, digest


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        examples = Path(__file__).resolve().parents[1] / "examples"
        self.source = self.root / "asymmetric_observation.gnn.md"
        self.source.write_bytes((examples / self.source.name).read_bytes())
        self.sha = digest(self.source.read_bytes())
        self.record = self.root / "asymmetric_observation.record.json"
        self.record.write_bytes((examples / self.record.name).read_bytes())
        self.doc = json.loads(self.record.read_bytes())

    def planned(self):
        return plan(self.record, self.source, "pymdp", 0)

    def test_asymmetric_nonuniform_rectangular_model(self):
        planned, problem = self.planned()
        self.assertEqual(planned["status"], "planned")
        self.assertEqual(problem.expected(), [2 / 3, 1 / 3])

    def test_unsupported_shapes_and_probability_errors(self):
        for key, value in [
            ("A_matrix", [[0.6, 0.1], [0.3, 0.2], [0.1, 0.5]]),
            ("A_matrix", [[1, 0]]),
            ("D_vector", [False, 1]),
            ("D_vector", [float("nan"), 1]),
            ("num_observation_modalities", 2),
            ("num_state_factors", True),
            ("matrix_provenance", {"A": {"derived": True}, "D": {"derived": False}}),
        ]:
            with self.subTest(key=key, value=value):
                doc = copy.deepcopy(self.doc)
                doc["extraction"][key] = value
                with self.assertRaises(Refused):
                    admit(doc, self.sha, 0)

    def test_zero_probability_and_out_of_range(self):
        self.doc["extraction"]["A_matrix"] = [[0, 0], [0.5, 0.5], [0.5, 0.5]]
        for obs in (-1, 0, 3):
            with self.subTest(obs=obs), self.assertRaises(Refused):
                admit(self.doc, self.sha, obs)

    def test_refuses_wrong_source_record_and_schema(self):
        planned, _ = plan(self.record, self.source, "pymdp", 0, "sha256:other")
        self.assertEqual(planned["status"], "refused")
        blank, _ = plan(self.record, self.source, "pymdp", 0, "")
        self.assertEqual(blank["status"], "refused")
        self.source.write_text("changed")
        self.assertEqual(self.planned()[0]["status"], "refused")
        self.record.write_bytes(b"{")
        self.assertEqual(self.planned()[0]["status"], "refused")

    def test_duplicate_scientific_parameter_is_refused_before_inference(self):
        raw = self.record.read_text()
        ambiguous = raw.replace('"A_matrix":', '"A_matrix": [], "A_matrix":', 1)
        self.assertNotEqual(ambiguous, raw)
        self.record.write_text(ambiguous)
        receipt, problem = self.planned()
        self.assertEqual(receipt["status"], "refused")
        self.assertIn("duplicate JSON key: A_matrix", receipt["detail"])
        self.assertIsNone(problem)

    def test_json_protocol_rejects_nonfinite_and_duplicate_values(self):
        for raw in (
            '{"x": [NaN]}',
            '{"x": 1e10000}',
            '{"x": -Infinity}',
            '{"source": 1, "source": 2}',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                loads(raw)

    def test_legacy_pymdp_probe_requires_the_archived_executor(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "evidence"
            / "pymdp-asymmetric-observation.json"
        )
        legacy = loads(path.read_bytes())
        latest, _ = self.planned()
        self.assertEqual(legacy["worker_sha256"], latest["worker_sha256"])
        with self.assertRaisesRegex(ValueError, "executor_version"):
            verify(legacy, latest)

    def test_catalog_must_bind_same_pair(self):
        cat = self.root / "catalog.json"
        entry = {
            "id": "case",
            "source_sha256": self.sha,
            "record_sha256": digest(self.record.read_bytes()),
        }
        data = {
            "schema": "gnn-model-catalog/v1",
            "revision": "a" * 40,
            "models": [entry],
        }
        cat.write_text(json.dumps(data))
        planned, _ = plan(self.record, self.source, "pymdp", 0, catalog=cat)
        self.assertEqual(planned["core_revision"], "a" * 40)
        entry["record_sha256"] = "different"
        cat.write_text(json.dumps(data))
        self.assertEqual(
            plan(self.record, self.source, "pymdp", 0, catalog=cat)[0]["status"],
            "refused",
        )

    def test_process_failure_is_distinct_from_missing(self):
        planned, problem = self.planned()
        unavailable = run(planned, problem, executable=str(self.root / "absent"))
        self.assertEqual(unavailable["status"], "unavailable")
        self.assertNotIn("exit_code", unavailable)

        for code, status in ((23, "failed"), (69, "unavailable")):
            with self.subTest(exit_code=code):
                worker = self.root / f"worker-{code}"
                worker.write_text(f"#!/bin/sh\necho 'worker diagnostic' >&2\nexit {code}\n")
                worker.chmod(worker.stat().st_mode | stat.S_IXUSR)
                receipt = run(planned, problem, executable=str(worker))
                self.assertEqual(receipt["status"], status)
                self.assertEqual(receipt["exit_code"], code)
                self.assertEqual(receipt["detail"], "worker diagnostic")

    def test_receipt_and_verify_reject_corruption(self):
        planned, problem = self.planned()
        worker = self.root / "runtime"
        result = {
            "posterior": problem.expected(),
            "runtime": {
                "python": "test",
                "inferactively-pymdp": "test",
                "jax": "test",
                "platform": "cpu",
            },
        }
        worker.write_text("#!/bin/sh\nprintf '%s\\n' '" + json.dumps(result) + "'\n")
        worker.chmod(worker.stat().st_mode | stat.S_IXUSR)
        receipt_file = self.root / "receipt.json"
        options = [
            str(self.record),
            "--source",
            str(self.source),
            "--observation",
            "0",
            "--backend",
            "pymdp",
            "--receipt",
            str(receipt_file),
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["run", *options, "--runtime", str(worker)]), 0)
            self.assertEqual(main(["verify", *options]), 0)
        receipt = json.loads(receipt_file.read_text())
        for value in (False, 0.0):
            with self.subTest(observation=value):
                receipt_file.write_text(json.dumps({**receipt, "observation": value}))
                error = io.StringIO()
                with redirect_stderr(error), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["verify", *options]), 4)
                self.assertIn("observation", error.getvalue())
        for key, value in [
            ("posterior", [1, 0]),
            ("output_sha256", "wrong"),
            ("worker_sha256", "wrong"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify({**receipt, key: value}, planned)

    def test_worker_timeout(self):
        worker = self.root / "runtime"
        worker.write_text("#!/bin/sh\nexec sleep 5\n")
        worker.chmod(0o700)
        planned, problem = self.planned()
        result = run(planned, problem, executable=str(worker), timeout=0.02)
        self.assertEqual(result["status"], "failed")
        self.assertIn("deadline", result["detail"])

    @unittest.skipUnless(os.name == "posix", "process group cleanup uses POSIX")
    def test_deadline_cancels_descendant_workers(self):
        marker = self.root / "descendant-survived"
        worker = self.root / "runtime"
        worker.write_text(
            "#!/bin/sh\n(sleep .35; touch '" + str(marker) + "') &\nwait\n"
        )
        worker.chmod(0o700)
        planned, problem = self.planned()
        result = run(planned, problem, executable=str(worker), timeout=0.12)
        self.assertEqual(result["status"], "failed")
        time.sleep(0.32)
        self.assertFalse(marker.exists())

    @unittest.skipUnless(
        os.environ.get("PYMDP_PYTHON"), "set PYMDP_PYTHON for native asymmetric probe"
    )
    def test_native_pymdp(self):
        planned, problem = self.planned()
        result = run(planned, problem, executable=os.environ["PYMDP_PYTHON"])
        self.assertEqual(result["status"], "passed", result)

    @unittest.skipUnless(
        os.environ.get("RXINFER_JULIA"), "set RXINFER_JULIA for native asymmetric probe"
    )
    def test_native_rxinfer(self):
        planned, problem = plan(self.record, self.source, "rxinfer", 0)
        project = os.environ.get("RXINFER_PROJECT")
        result = run(
            planned,
            problem,
            executable=os.environ["RXINFER_JULIA"],
            julia_project=Path(project) if project else None,
        )
        self.assertEqual(result["status"], "passed", result)
