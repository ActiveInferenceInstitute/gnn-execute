import importlib.util
import io
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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


class RunScriptGuardTest(unittest.TestCase):
    def test_guard_rejects_unsupported_optimized_python(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            helper = temp / "guard-helper.py"
            helper.write_text(
                "import sys\n"
                "if len(sys.argv) >= 3 and sys.argv[1] == '-c':\n"
                "    sys.version_info = (3, 13, 0)\n"
                "    exec(compile(sys.argv[2], '<guard>', 'exec'), {'__name__': '__main__'})\n"
                "    raise SystemExit(0)\n"
                "print('UNITTEST_REACHED', file=sys.stderr)\n"
                "raise SystemExit(0)\n"
            )
            fake = temp / "fake-python"
            fake.write_text(
                "#!/bin/sh\nexec "
                + shlex.quote(sys.executable)
                + " "
                + shlex.quote(str(helper))
                + ' "$@"\n'
            )
            fake.chmod(0o700)
            env = {**os.environ, "PYTHON": str(fake), "PYTHONOPTIMIZE": "1"}
            completed = subprocess.run(
                [str(ROOT / "run.sh")],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("select Python 3.14 or 3.15 through PYTHON", completed.stderr)
        self.assertNotIn("UNITTEST_REACHED", completed.stderr)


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


class ReceiptDestinationTest(unittest.TestCase):
    def _rxinfer_options(self, project):
        examples = ROOT / "examples"
        return [
            str(examples / "asymmetric_observation.record.json"),
            "--source",
            str(examples / "asymmetric_observation.gnn.md"),
            "--backend",
            "rxinfer",
            "--observation",
            "0",
            "--julia-project",
            str(project),
            "--runtime",
            str(project.parent / "absent-julia"),
        ]

    def test_rxinfer_plan_cannot_replace_or_create_versioned_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "Project.toml").write_text("[deps]\n")
            (project / "Manifest.toml").write_text('manifest_format = "2.1"\n')
            manifest = project / "Manifest-v1.13.toml"
            options = self._rxinfer_options(project)
            for existing in (False, True):
                with self.subTest(existing=existing):
                    if existing:
                        manifest.write_bytes(b'manifest_format = "2.1"\n')
                    with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
                        main(["plan", *options, "--receipt", str(manifest)])
                    self.assertEqual(raised.exception.code, 2)
                    if existing:
                        self.assertEqual(manifest.read_bytes(), b'manifest_format = "2.1"\n')
                    else:
                        self.assertFalse(manifest.exists())

    def test_receipt_cannot_sever_manifest_directory_link(self):
        for name in ("Manifest.toml", "Manifest-v1.13.toml"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                project = Path(directory)
                (project / "Project.toml").write_text("[deps]\n")
                actual = project / "actual"
                actual.mkdir()
                payload = b'manifest_format = "2.1"\n'
                (actual / name).write_bytes(payload)
                alias = project / "indirect"
                alias.symlink_to(actual, target_is_directory=True)
                manifest = project / name
                manifest.symlink_to(alias / name)
                options = self._rxinfer_options(project)
                with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
                    main(["plan", *options, "--receipt", str(alias)])
                self.assertEqual(raised.exception.code, 2)
                self.assertTrue(alias.is_symlink())
                self.assertEqual(manifest.read_bytes(), payload)

    def test_rxinfer_plan_reserves_case_alias_of_absent_versioned_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            (project / "Project.toml").write_text("[deps]\n")
            (project / "Manifest.toml").write_text('manifest_format = "2.1"\n')
            alias = root / "project-alias"
            alias.symlink_to(project, target_is_directory=True)
            destination = alias / "manifest-V1.13.TOML"
            options = self._rxinfer_options(project)
            with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
                main(["plan", *options, "--receipt", str(destination)])
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(destination.exists())

    def test_rxinfer_refuses_output_in_hashed_dependency_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            project = temp / "project"
            dependency = temp / "dependency"
            nested = dependency / "nested"
            external = temp / "external"
            project.mkdir()
            nested.mkdir(parents=True)
            external.mkdir()
            (project / "Project.toml").write_text("[deps]\n")
            (project / "Manifest.toml").write_text(
                'manifest_format = "2.1"\n'
                "[[deps.Fallback]]\n"
                'path = "../dependency-sibling"\n'
            )
            (project / "Manifest-v1.13.toml").write_text(
                'manifest_format = "2.1"\n'
                "[[deps.InvalidPath]]\n"
                "path = 42\n"
                "[[deps.Pathless]]\n"
                "dev = true\n"
                "[[deps.LocalPackage]]\n"
                'path = "../dependency"\n'
                "[[Package]]\n"
                'path = "../unnamed"\n'
                "[[Package]]\n"
                'name = "LocalFile"\n'
                'path = "../other.jl"\n'
            )
            other_dependency = temp / "other.jl"
            other_dependency.write_bytes(b"keep the other dependency")
            existing = nested / "existing.json"
            existing.write_bytes(b"keep the dependency contents")
            outside = temp / "outside.json"
            outside.write_bytes(b"keep the outside contents")
            final_symlink = dependency / "final.json"
            final_symlink.symlink_to(outside)
            (nested / "linked").symlink_to(external, target_is_directory=True)
            external_file = temp / "linked.json"
            external_file.write_bytes(b"keep the linked contents")
            (nested / "file").symlink_to(external_file)
            alias = temp / "dependency-alias"
            alias.symlink_to(dependency, target_is_directory=True)

            options = self._rxinfer_options(project)
            for command, target in (
                ("plan", alias / "new.json"),
                ("run", existing),
                ("plan", final_symlink),
                ("run", external / "new.json"),
                ("run", external_file),
                ("plan", other_dependency),
            ):
                with self.subTest(command=command, target=target):
                    before = target.read_bytes() if target.exists() else None
                    stderr = io.StringIO()
                    with self.assertRaises(SystemExit) as raised, redirect_stderr(stderr):
                        main([command, *options, "--receipt", str(target)])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("outside Julia path dependencies", stderr.getvalue())
                    self.assertEqual(target.read_bytes() if target.exists() else None, before)
            self.assertTrue(final_symlink.is_symlink())

            sibling = temp / "dependency-sibling"
            sibling.mkdir()
            receipt = sibling / "receipt.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["plan", *options, "--receipt", str(receipt)]), 0)
            self.assertTrue(receipt.is_file())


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
