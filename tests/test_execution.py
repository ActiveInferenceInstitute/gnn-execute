"""Exercise admission, orientation, integrity and process failures at public entry points."""

import copy
import io
import json
import os
import shlex
import stat
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gnn_execute.cli import main
from gnn_execute.execution import (
    CONTROLLED_WORKERS,
    WORKERS,
    plan,
    run,
    verify,
)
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

    def fake_worker(self, name, result, marker=None):
        script = self.root / name
        lines = ["#!/bin/sh", "cat >/dev/null"]
        if marker is not None:
            lines.append(f"env > {shlex.quote(str(marker))}")
        lines.append("printf '%s\\n' '" + json.dumps(result) + "'")
        script.write_text("\n".join(lines) + "\n")
        script.chmod(0o700)
        return script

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
        os.name == "posix" and hasattr(os, "setsid"),
        "detached process cleanup uses POSIX setsid",
    )
    def test_deadline_cancels_detached_descendants(self):
        ready = self.root / "detached-ready"
        marker = self.root / "detached-survived"
        script = self.root / "detached.py"
        script.write_text(
            "import os, pathlib, time\n"
            "os.setsid()\n"
            f"pathlib.Path({str(ready)!r}).write_text(str(os.getpid()))\n"
            "time.sleep(1.4)\n"
            f"pathlib.Path({str(marker)!r}).touch()\n"
        )
        worker = self.root / "detached-runtime"
        worker.write_text(
            "#!/bin/sh\n"
            + shlex.quote(sys.executable)
            + " "
            + shlex.quote(str(script))
            + " &\nwait\n"
        )
        worker.chmod(0o700)
        planned, problem = self.planned()
        started = time.monotonic()
        result = run(planned, problem, executable=str(worker), timeout=0.8)
        elapsed = time.monotonic() - started
        self.assertEqual(result["status"], "failed")
        self.assertIn("deadline", result["detail"])
        self.assertLess(elapsed, 3.0)
        self.assertTrue(ready.exists())
        time.sleep(0.8)
        self.assertFalse(marker.exists())

    def test_workers_do_not_inherit_host_controls_or_secrets(self):
        sentinel = {
            "XLA_FLAGS": "sentinel-xla-flag",
            "JAX_COMPILATION_CACHE_DIR": "sentinel-jax-cache",
            "JULIA_LOAD_PATH": "sentinel-julia-load",
            "LD_PRELOAD": "sentinel-preload",
            "GITHUB_TOKEN": "sentinel-github-token",
            "AWS_SECRET_ACCESS_KEY": "sentinel-aws-secret",
            "SSH_AUTH_SOCK": "sentinel-ssh-sock",
            "JULIA_DEPOT_PATH": "sentinel-julia-depot",
        }
        planned, problem = self.planned()
        marker = self.root / "pymdp-env"
        worker = self.fake_worker(
            "pymdp-env-worker",
            {
                "posterior": problem.expected(),
                "runtime": {
                    "python": "test",
                    "inferactively-pymdp": "test",
                    "jax": "test",
                    "platform": "cpu",
                },
            },
            marker,
        )
        with patch.dict(os.environ, sentinel):
            receipt = run(planned, problem, executable=str(worker), timeout=5)
        self.assertEqual(receipt["status"], "passed", receipt)
        seen = marker.read_text()
        for value in sentinel.values():
            self.assertNotIn(value, seen)
        self.assertIn("JAX_PLATFORMS=cpu", seen)
        self.assertIn("JAX_ENABLE_X64=true", seen)

        rx_plan, rx_problem = plan(self.record, self.source, "rxinfer", 0)
        project = self.root / "env-project"
        project.mkdir()
        (project / "Project.toml").write_text("[deps]\n")
        (project / "Manifest.toml").write_text('manifest_format = "2.1"\n')
        marker = self.root / "rxinfer-env"
        worker = self.fake_worker(
            "rxinfer-env-worker",
            {
                "posterior": rx_problem.expected(),
                "runtime": {"julia": "test", "RxInfer": "test"},
            },
            marker,
        )
        with patch.dict(os.environ, sentinel):
            receipt = run(
                rx_plan,
                rx_problem,
                executable=str(worker),
                julia_project=project,
                timeout=5,
            )
        self.assertEqual(receipt["status"], "passed", receipt)
        seen = marker.read_text()
        for key, value in sentinel.items():
            if key == "JULIA_DEPOT_PATH":
                self.assertIn("JULIA_DEPOT_PATH=" + value, seen)
            else:
                self.assertNotIn(value, seen)
        self.assertIn("JULIA_LOAD_PATH=@:@stdlib", seen)

    def test_rxinfer_requires_manifest_and_binds_path_dependencies(self):
        planned, problem = plan(self.record, self.source, "rxinfer", 0)
        project = self.root / "project"
        project.mkdir()
        (project / "Project.toml").write_text("[deps]\n")
        worker = self.fake_worker(
            "rxinfer-project-worker",
            {
                "posterior": problem.expected(),
                "runtime": {"julia": "test", "RxInfer": "test"},
            },
        )
        missing = run(
            planned,
            problem,
            executable=str(worker),
            julia_project=project,
            timeout=5,
        )
        self.assertEqual(missing["status"], "unavailable")
        self.assertIn("manifest", missing["detail"].lower())

        dependency = self.root / "LocalPackage"
        (dependency / "src").mkdir(parents=True)
        (dependency / "src" / "LocalPackage.jl").write_text(
            "module LocalPackage end\n"
        )
        (project / "Manifest.toml").write_text(
            'manifest_format = "2.1"\n'
            "[[deps.LocalPackage]]\n"
            'path = "../LocalPackage"\n'
        )
        receipt = run(
            planned,
            problem,
            executable=str(worker),
            julia_project=project,
            timeout=5,
        )
        self.assertEqual(receipt["status"], "passed", receipt)
        self.assertEqual(
            receipt["path_dependencies"],
            {"LocalPackage": digest(b"file\0src/LocalPackage.jl\0module LocalPackage end\n\0")},
        )
        verify(receipt, planned, project)
        (dependency / "src" / "LocalPackage.jl").write_text(
            "module LocalPackage\nconst CHANGED = true\nend\n"
        )
        with self.assertRaisesRegex(ValueError, "Julia project"):
            verify(receipt, planned, project)

    def test_rxinfer_binds_each_same_named_path_dependency_by_uuid(self):
        planned, problem = plan(self.record, self.source, "rxinfer", 0)
        project = self.root / "project"
        project.mkdir()
        (project / "Project.toml").write_text("[deps]\n")
        first, second = self.root / "first.jl", self.root / "second.jl"
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        first_uuid = "11111111-1111-4111-8111-111111111111"
        second_uuid = "22222222-2222-4222-8222-222222222222"
        fallback = project / "Manifest.toml"
        fallback.write_text(
            'manifest_format = "2.1"\n'
            "[[deps.Fallback]]\n"
            'path = "../absent.jl"\n'
        )
        manifest = project / "Manifest-v1.13.toml"
        manifest.write_text(
            'manifest_format = "2.1"\n'
            "[[deps.LocalPackage]]\n"
            f'uuid = "{first_uuid}"\n'
            'path = "../first.jl"\n'
            "[[deps.LocalPackage]]\n"
            f'uuid = "{second_uuid}"\n'
            'path = "../second.jl"\n'
        )
        worker = self.fake_worker(
            "rxinfer-distinct-uuid-worker",
            {
                "posterior": problem.expected(),
                "runtime": {"julia": "test", "RxInfer": "test"},
            },
        )
        receipt = run(
            planned, problem, executable=str(worker), julia_project=project, timeout=5
        )
        self.assertEqual(receipt["status"], "passed", receipt)
        self.assertEqual(
            receipt["path_dependencies"],
            {"LocalPackage": {first_uuid: digest(b"first"), second_uuid: digest(b"second")}},
        )
        manifest_bytes = manifest.read_bytes()
        self.assertEqual(receipt["manifest_sha256"], digest(manifest_bytes))
        verify(receipt, planned, project)
        manifest.write_bytes(manifest_bytes + b"# selected manifest changed\n")
        with self.assertRaisesRegex(ValueError, "Julia project"):
            verify(receipt, planned, project)
        manifest.write_text("[invalid\n")
        with self.assertRaisesRegex(ValueError, "Julia manifest is invalid"):
            verify(receipt, planned, project)
        manifest.write_bytes(manifest_bytes)
        fallback.unlink()
        verify(receipt, planned, project)
        legacy = {**receipt, "path_dependencies": {"LocalPackage": digest(b"second")}}
        with self.assertRaisesRegex(ValueError, "Julia project"):
            verify(legacy, planned, project)
        for path in (first, second):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Julia project"):
                    verify(receipt, planned, project)
                path.write_bytes(original)

    def test_path_dependency_digest_covers_symlinked_subdirectory_contents(self):
        planned, problem = plan(self.record, self.source, "rxinfer", 0)
        project = self.root / "project"
        project.mkdir()
        (project / "Project.toml").write_text("[deps]\n")
        dependency = self.root / "LocalPackage"
        (dependency / "src").mkdir(parents=True)
        (dependency / "src" / "LocalPackage.jl").write_text(
            "module LocalPackage end\n"
        )
        linked = self.root / "LinkedData"
        (linked / "nested").mkdir(parents=True)
        (linked / "nested" / "values.jl").write_text("const VALUES = 1\n")
        (dependency / "linked").symlink_to(linked, target_is_directory=True)
        (project / "Manifest.toml").write_text(
            'manifest_format = "2.1"\n'
            "[[deps.LocalPackage]]\n"
            'path = "../LocalPackage"\n'
        )
        worker = self.fake_worker(
            "rxinfer-symlink-worker",
            {
                "posterior": problem.expected(),
                "runtime": {"julia": "test", "RxInfer": "test"},
            },
        )
        receipt = run(
            planned,
            problem,
            executable=str(worker),
            julia_project=project,
            timeout=5,
        )
        self.assertEqual(receipt["status"], "passed", receipt)
        verify(receipt, planned, project)
        (linked / "nested" / "values.jl").write_text("const VALUES = 2\n")
        with self.assertRaisesRegex(ValueError, "Julia project"):
            verify(receipt, planned, project)

    def test_verify_rejects_boolean_and_noncanonical_numeric_fields(self):
        doc = copy.deepcopy(self.doc)
        doc["extraction"]["A_matrix"] = [[1.0, 0.0], [0.0, 0.5], [0.0, 0.5]]
        record = self.root / "deterministic.record.json"
        record.write_text(json.dumps(doc))
        planned, problem = plan(record, self.source, "pymdp", 0)
        self.assertEqual(planned["expected_posterior"], [1.0, 0.0])
        worker = self.fake_worker(
            "deterministic-worker",
            {
                "posterior": [1.0, 0.0],
                "runtime": {
                    "python": "test",
                    "inferactively-pymdp": "test",
                    "jax": "test",
                    "platform": "cpu",
                },
            },
        )
        receipt = run(planned, problem, executable=str(worker), timeout=5)
        self.assertEqual(receipt["status"], "passed", receipt)
        verify(receipt, planned)
        for patch_values in (
            {"expected_posterior": [True, False]},
            {"expected_posterior": [1, 0]},
            {"expected_posterior": [1.0, -0.0]},
            {"max_abs_error": False},
            {"max_abs_error": 0},
        ):
            with self.subTest(patch=patch_values), self.assertRaisesRegex(
                ValueError, "receipt|numerical error"
            ):
                verify({**receipt, **patch_values}, planned)

    def test_receipt_cannot_replace_symlinks_in_julia_dependency_path(self):
        project = self.root / "julia-project"
        project.mkdir()
        (project / "Project.toml").write_text("[deps]\n")
        actual = self.root / "actual"
        (actual / "nested").mkdir(parents=True)
        (actual / "LocalPackage.jl").write_text("module LocalPackage end\n")
        hop = self.root / "hop"
        hop.symlink_to(actual, target_is_directory=True)
        alias = self.root / "alias"
        alias_target = Path("hop/nested")
        alias.symlink_to(alias_target, target_is_directory=True)
        (project / "Manifest.toml").write_text(
            'manifest_format = "2.1"\n'
            "[[deps.LocalPackage]]\n"
            'path = "../alias/../LocalPackage.jl"\n'
        )
        options = [
            str(self.record),
            "--source",
            str(self.source),
            "--backend",
            "rxinfer",
            "--observation",
            "0",
            "--julia-project",
            str(project),
        ]
        for target, expected_link in ((alias, alias_target), (hop, actual)):
            with self.subTest(target=target):
                stderr = io.StringIO()
                with self.assertRaises(SystemExit) as raised, redirect_stderr(stderr):
                    main(["plan", *options, "--receipt", str(target)])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("outside Julia path dependencies", stderr.getvalue())
                self.assertEqual(target.readlink(), expected_link)

    def test_receipt_cannot_alias_julia_project_or_worker(self):
        project = self.root / "julia-project"
        project.mkdir()
        project_file = project / "Project.toml"
        manifest_file = project / "Manifest.toml"
        project_file.write_text("[deps]\n")
        manifest_file.write_text('manifest_format = "2.1"\n')
        hard = self.root / "hard-manifest"
        hard.hardlink_to(manifest_file)
        link = self.root / "link-project"
        link.symlink_to(project_file)
        options = [
            str(self.record),
            "--source",
            str(self.source),
            "--backend",
            "rxinfer",
            "--observation",
            "0",
            "--julia-project",
            str(project),
        ]
        for target in (project_file, manifest_file, hard, link):
            before = target.read_bytes()
            with self.subTest(target=target):
                with self.assertRaises(SystemExit) as raised, redirect_stderr(
                    io.StringIO()
                ):
                    main(["plan", *options, "--receipt", str(target)])
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(target.read_bytes(), before)

        worker = self.root / "selected-worker.py"
        worker.write_text("# selected worker\n")
        before = worker.read_bytes()
        with patch.dict(WORKERS, {"pymdp": worker}):
            with self.assertRaises(SystemExit) as raised, redirect_stderr(
                io.StringIO()
            ):
                main(
                    [
                        "plan",
                        str(self.record),
                        "--source",
                        str(self.source),
                        "--backend",
                        "pymdp",
                        "--observation",
                        "0",
                        "--receipt",
                        str(worker),
                    ]
                )
            self.assertEqual(raised.exception.code, 2)
        self.assertEqual(worker.read_bytes(), before)

        controlled = self.root / "selected-controlled-worker.py"
        controlled.write_text("# selected controlled worker\n")
        before = controlled.read_bytes()
        with patch.dict(CONTROLLED_WORKERS, {"pymdp": controlled}):
            with self.assertRaises(SystemExit) as raised, redirect_stderr(
                io.StringIO()
            ):
                main(
                    [
                        "plan",
                        str(self.record),
                        "--source",
                        str(self.source),
                        "--backend",
                        "pymdp",
                        "--observations",
                        "0",
                        "2",
                        "--actions",
                        "0",
                        "--receipt",
                        str(controlled),
                    ]
                )
            self.assertEqual(raised.exception.code, 2)
        self.assertEqual(controlled.read_bytes(), before)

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
