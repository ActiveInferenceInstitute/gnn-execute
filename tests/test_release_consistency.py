"""Check release version anchors and the pinned-reader pointer against repository files."""

import json
import re
import tomllib
import unittest
from pathlib import Path

from gnn_execute import __version__

ROOT = Path(__file__).resolve().parents[1]

PIN_TAG = "v6.0.0"
CURRENT_V6 = "fe5f9cc0d717e71e3855e0029843da4cc98ef3d4"
FORMER_V6 = "574a43ed25670d52e1e6c0a8418ab25cb2f47041"
FORMER_CATALOG = "ea5132424026d2d3659acff06abbc2eba990fb67"
PAIRED_READER = "65363ceda82a1ee5e048e307bef96078de625829"
PAIRED_VERSION = "2026.12.12"


def scalar(text: str, key: str) -> str:
    match = re.search(rf"(?m)^{re.escape(key)}:\s*(.+?)\s*$", text)
    if match is None:
        raise AssertionError(f"missing {key}")
    return match.group(1).strip().strip('"')


class ReleaseVersionTest(unittest.TestCase):
    def test_version_anchors_agree(self):
        expected = __version__.removeprefix("v")
        pyproject = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(pyproject["project"]["version"].removeprefix("v"), expected)
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertEqual(scalar(citation, "version").removeprefix("v"), expected)
        calendar = json.loads(
            (ROOT / ".github/calendar-release.json").read_text(encoding="utf-8")
        )
        tag_parts = calendar["tag"].removeprefix("v").split(".")
        self.assertEqual(".".join(str(int(p)) for p in tag_parts), expected)
        self.assertEqual(scalar(citation, "date-released"), "-".join(tag_parts[:3]))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        headline = re.search(r"\*\*Cite v([^\s*]+)\*\*", readme)
        self.assertIsNotNone(headline)
        self.assertEqual(headline.group(1), expected)
        heading = re.search(r"(?m)^## Version ([^\s]+)$", readme)
        self.assertIsNotNone(heading)
        self.assertEqual(heading.group(1), expected)
        references = (ROOT / "docs/manuscript/references.bib").read_text(
            encoding="utf-8"
        )
        bibliography = re.search(
            r"title = \{gnn-execute, version ([^}]+)\}", references
        )
        self.assertIsNotNone(bibliography)
        self.assertEqual(bibliography.group(1), "2026.12.16")


class PinnedReaderTest(unittest.TestCase):
    def test_pointer_documents_history_rewrite_and_records_keep_former_identifier(
        self,
    ):
        pin = json.loads(
            (ROOT / ".github/gnn-pin.json").read_text(encoding="utf-8")
        )
        self.assertEqual(pin["tag"], PIN_TAG)
        self.assertEqual(pin["commit"], CURRENT_V6)
        pointer = (ROOT / ".github/GNN.md").read_text(encoding="utf-8")
        for fragment in (
            CURRENT_V6,
            FORMER_V6,
            PIN_TAG,
            "same Git tree",
            "gnn-pin.json",
            "does not read the bundled records or receipts",
        ):
            self.assertIn(fragment, pointer)
        reproducibility = (
            ROOT / "docs/manuscript/06_reproducibility.md"
        ).read_text(encoding="utf-8")
        for fragment in (
            "ea5132424026",
            "f3645690ecc6",
            "574a43ed2567",
            "fe5f9cc0d717",
            "same Git tree",
        ):
            self.assertIn(fragment, reproducibility)
        record = json.loads(
            (ROOT / "examples/controlled_observation.record.json").read_text(
                encoding="utf-8"
            )
        )
        reference = json.loads(
            (ROOT / "examples/controlled_observation.reference.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(record["gnn"]["commit"], FORMER_V6)
        self.assertEqual(reference["reader_revision"], FORMER_V6)
        for path in sorted((ROOT / "evidence").glob("*.json")):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt.get("schema") == "gnn-execution-receipt/v1" and receipt.get(
                "core_revision"
            ):
                self.assertEqual(receipt["core_revision"], FORMER_CATALOG, path.name)
            elif receipt.get("schema") == "gnn-execution-receipt/v2":
                self.assertEqual(receipt["core_revision"], FORMER_V6, path.name)

    def test_paired_sensor_example_documents_bound_calendar_reader(self):
        pointer = (ROOT / ".github/GNN.md").read_text(encoding="utf-8")
        binding = json.loads(
            (ROOT / "examples/paired/studies/sensor/binding.json").read_text(
                encoding="utf-8"
            )
        )
        record = json.loads(
            (ROOT / "examples/paired/studies/sensor/model.record.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(binding["reader"], record["gnn"])
        self.assertEqual(binding["reader"]["commit"], PAIRED_READER)
        self.assertEqual(binding["reader"]["version"], PAIRED_VERSION)
        for fragment in (PAIRED_READER, PAIRED_VERSION):
            self.assertIn(fragment, pointer)
