import copy
import json
import os
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

from gnn_execute.execution import plan, run, verify
from gnn_execute.jsonio import loads
from gnn_execute.model import Refused, admit_controlled, digest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/controlled_observation.gnn.md"
RECORD = ROOT / "examples/controlled_observation.record.json"
REFERENCE = ROOT / "examples/controlled_observation.reference.json"
SOURCE_HASH = digest(SOURCE.read_bytes())
EXPECTED = [[11 / 39, 28 / 39], [11 / 144, 133 / 144]]


def controlled_plan(backend, action):
    return plan(
        RECORD, SOURCE, backend, None,
        catalog=REFERENCE, observations=[0, 2], actions=[action],
    )


def archived_plan(backend, action):
    """Use the historical release contract, keeping every other field live."""
    current, _ = controlled_plan(backend, action)
    return {**current, "executor_version": "2026.12.12"}


class ControlledTests(unittest.TestCase):
    def test_historical_measurements_cannot_attest_a_new_executor(self):
        current, _ = controlled_plan("pymdp", 1)
        receipt = loads((ROOT / "evidence/pymdp-controlled-action-1.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "executor_version"):
            verify(receipt, current)
        with self.assertRaisesRegex(ValueError, "executor_version"):
            verify({**receipt, "executor_version": "unknown"}, archived_plan("pymdp", 1))


    def test_packaged_cpu_lock_matches_measured_evidence(self):
        metadata = loads((ROOT / "evidence/pymdp-cpu-lock.json").read_bytes())
        lock = files("gnn_execute").joinpath(
            "backends", "pymdp-linux-cp314-x86_64.requirements.txt"
        ).read_bytes()
        self.assertEqual(digest(lock), "sha256:" + metadata["lock_sha256"])
        pins = [line for line in lock.decode().splitlines() if not line.startswith("#")]
        self.assertEqual(pins, [
            f"{wheel['name']}=={wheel['version']} --hash=sha256:{wheel['sha256']}"
            for wheel in metadata["artifacts"]
        ])
        self.assertTrue(all(wheel["verified_installed_files"] for wheel in metadata["artifacts"]))
        for name, expected in metadata["native_measurements_sha256"].items():
            self.assertEqual(digest((ROOT / "evidence" / name).read_bytes()), "sha256:" + expected)

    def test_qualified_actions_change_only_the_next_posterior(self):
        for backend in ("pymdp", "rxinfer"):
            for action, expected in enumerate(EXPECTED):
                with self.subTest(backend=backend, action=action):
                    receipt = loads(
                        (ROOT / "evidence" / f"{backend}-controlled-action-{action}.json").read_bytes()
                    )
                    planned = archived_plan(backend, action)
                    self.assertEqual(planned["expected_posteriors"], [[2 / 3, 1 / 3], expected])
                    verify(receipt, planned)
                    other = archived_plan(backend, 1 - action)
                    with self.assertRaisesRegex(ValueError, "actions"):
                        verify(receipt, other)

    def test_verify_rejects_numerically_equal_noninteger_selectors(self):
        receipt = loads((ROOT / "evidence/pymdp-controlled-action-1.json").read_bytes())
        planned = archived_plan("pymdp", 1)
        verify(receipt, planned)
        for field, value in (
            ("actions", [True]),
            ("actions", [1.0]),
            ("observations", [False, 2]),
            ("observations", [0, 2.0]),
        ):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                verify({**receipt, field: value}, planned)

    def test_reference_case_requires_integer_selectors(self):
        reference = loads(REFERENCE.read_bytes())
        for field, value in (("actions", [False]), ("observations", [0, 2.0])):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "reference.json"
                case = {**reference["cases"][0], field: value}
                path.write_text(json.dumps({**reference, "cases": [case]}))
                receipt, problem = plan(
                    RECORD, SOURCE, "pymdp", None, catalog=path, observations=[0, 2], actions=[0]
                )
                self.assertIsNone(problem)
                self.assertEqual(receipt["status"], "refused")
                self.assertIn("matching selector", receipt["detail"])

    def test_invalid_axis_provenance_shape_and_action_are_refused(self):
        original = loads(RECORD.read_bytes())
        for patch in (
            {"declared_order_explicit": False},
            {"declared_order": ["previous_state", "next_state", "action"]},
            {"canonical_order": ["action", "next_state", "previous_state"]},
            {"contradiction": True},
            {"shape": [2, 2, 1]},
            {"derived": True},
        ):
            with self.subTest(patch=patch), self.assertRaisesRegex(Refused, "canonical"):
                record = copy.deepcopy(original)
                record["extraction"]["matrix_provenance"]["B"].update(patch)
                admit_controlled(record, SOURCE_HASH, [0, 2], [0])
        for actions in ([True], [2], [-1], [], [0, 1]):
            with self.subTest(actions=actions), self.assertRaises(Refused):
                admit_controlled(original, SOURCE_HASH, [0, 2], actions)
        for observations in ([0, True], [0, 3], [0], [0, 1, 2]):
            with self.subTest(observations=observations), self.assertRaises(Refused):
                admit_controlled(original, SOURCE_HASH, observations, [0])

    def test_rejects_nonstochastic_transition_and_zero_next_mass(self):
        record = loads(RECORD.read_bytes())
        record["extraction"]["B_matrix"][0][0][0] = 0.8
        with self.assertRaisesRegex(Refused, "B column"):
            admit_controlled(record, SOURCE_HASH, [0, 2], [0])
        record = loads(RECORD.read_bytes())
        record["extraction"]["A_matrix"] = [[1, 1], [0, 0], [0, 0]]
        with self.assertRaisesRegex(Refused, "zero mass"):
            admit_controlled(record, SOURCE_HASH, [0, 2], [0])

    def test_rejects_missing_posterior_and_state_axis_drift(self):
        planned = archived_plan("pymdp", 0)
        receipt = loads((ROOT / "evidence/pymdp-controlled-action-0.json").read_bytes())
        modified = {**receipt, "state_labels": receipt["state_labels"][::-1]}
        with self.assertRaisesRegex(ValueError, "state_labels"):
            verify(modified, planned)
        modified = {**receipt, "posteriors": receipt["posteriors"][1:]}
        with self.assertRaisesRegex(ValueError, "one posterior per observation"):
            verify(modified, planned)

    def test_requires_matching_reference_selector_source_and_rational_posterior(self):
        candidate = loads(REFERENCE.read_bytes())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            for key, value, message in (
                ("schema", "gnn-model-catalog/v1", "controlled-reference"),
                ("source_sha256", digest(b"other source"), "source and record"),
                ("cases", [candidate["cases"][1]], "matching selector"),
                ("reader_revision", "0" * 40, "reader revision"),
            ):
                with self.subTest(key=key):
                    path.write_text(json.dumps({**candidate, key: value}))
                    refused, problem = plan(
                        RECORD, SOURCE, "pymdp", None,
                        catalog=path, observations=[0, 2], actions=[0],
                    )
                    self.assertEqual(refused["status"], "refused")
                    self.assertIsNone(problem)
                    self.assertIn(message, refused["detail"])

            candidate["cases"][0]["posteriors"][1].reverse()
            path.write_text(json.dumps(candidate))
            refused, problem = plan(
                RECORD, SOURCE, "pymdp", None,
                catalog=path, observations=[0, 2], actions=[0],
            )
            self.assertIsNone(problem)
            self.assertIn("independent filter", refused["detail"])

    def test_reference_tensors_must_match_record_extraction(self):
        original = loads(REFERENCE.read_bytes())
        mutations = (
            ("D", lambda value: value.reverse()),
            ("A", lambda value: value[0].__setitem__(0, "1/2")),
            ("B", lambda value: value[1][0].__setitem__(1, "1/5")),
            ("A", lambda value: value.pop()),
            ("B", lambda value: value[0][0].pop()),
        )
        for name, mutate in mutations:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                candidate = copy.deepcopy(original)
                mutate(candidate[name])
                path = Path(directory) / "reference.json"
                path.write_text(json.dumps(candidate))
                refused, problem = plan(
                    RECORD, SOURCE, "pymdp", None,
                    catalog=path, observations=[0, 2], actions=[0],
                )
                self.assertEqual(refused["status"], "refused")
                self.assertIsNone(problem)
                self.assertIn(
                    f"controlled reference {name} differs from the record extraction",
                    refused["detail"],
                )

    def qualify(self, backend, executable, project=None):
        for action, expected in enumerate(EXPECTED):
            with self.subTest(action=action):
                planned, problem = controlled_plan(backend, action)
                receipt = run(planned, problem, executable, project, timeout=180)
                self.assertEqual(receipt["status"], "passed", receipt)
                self.assertEqual(receipt["expected_posteriors"], [[2 / 3, 1 / 3], expected])
                verify(receipt, planned, project)

    @unittest.skipUnless(os.environ.get("PYMDP_PYTHON"), "set PYMDP_PYTHON")
    def test_native_pymdp(self):
        self.qualify("pymdp", os.environ["PYMDP_PYTHON"])

    @unittest.skipUnless(os.environ.get("RXINFER_JULIA"), "set RXINFER_JULIA")
    def test_native_rxinfer(self):
        configured = os.environ.get("RXINFER_PROJECT")
        self.qualify("rxinfer", os.environ["RXINFER_JULIA"], Path(configured) if configured else None)
