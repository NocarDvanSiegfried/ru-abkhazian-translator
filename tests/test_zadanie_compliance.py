"""Static checks against zadanie.md and plan.md contest requirements."""

from __future__ import annotations

import re
import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import OUTPUT_PATH, WORKSPACE_DIR
from src.dataset_prep import ABKHAZ_LETTER_RE
from src.submission_pack import NLLB_REQUIRED_FILES, should_exclude_pack_path

YANDEX_BASE = re.compile(r"FROM\s+cr\.yandex/.+/pytorch/pytorch:")
CONTEST_ABKHAZ_ALPHABET = set("ӷӡқҟԥҭҳҵҷҽҿҩџьәҕҧ")
MAX_IMAGE_BYTES = 20 * 1024**3
MAX_ZIP_BYTES = 20 * 1024**3


class ZadanieComplianceTest(unittest.TestCase):
    def test_abkhaz_alphabet_includes_contest_letters(self) -> None:
        pattern_letters = set(ABKHAZ_LETTER_RE.pattern.strip("[]"))
        self.assertTrue(
            CONTEST_ABKHAZ_ALPHABET.issubset(pattern_letters),
            f"Missing letters: {CONTEST_ABKHAZ_ALPHABET - pattern_letters}",
        )

    def test_dockerfile_uses_yandex_base(self) -> None:
        content = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(content, YANDEX_BASE)
        self.assertIn("HF_HUB_OFFLINE", content)
        self.assertIn("TRANSFORMERS_OFFLINE", content)

    def test_solution_output_path(self) -> None:
        self.assertEqual(OUTPUT_PATH.name, "output.json")
        self.assertEqual(OUTPUT_PATH.parent, WORKSPACE_DIR)

    def test_submission_pack_excludes_macosx(self) -> None:
        self.assertTrue(should_exclude_pack_path("__MACOSX/foo"))

    def test_weights_have_required_files_when_present(self) -> None:
        weights = ROOT / "weights"
        if not weights.is_dir():
            self.skipTest("weights/ not present")
        for name in NLLB_REQUIRED_FILES:
            path = weights / name
            if not path.exists():
                self.skipTest(f"weights missing {name} (download/export first)")

    def test_submission_zip_layout_when_present(self) -> None:
        archive = ROOT / "submission.zip"
        if not archive.is_file():
            self.skipTest("submission.zip not built")
        self.assertLess(archive.stat().st_size, MAX_ZIP_BYTES)
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
        top_level = {n.split("/")[0] for n in names if n and not n.endswith("/")}
        self.assertIn("Dockerfile", top_level)
        self.assertIn("solution.py", top_level)
        self.assertIn("weights", top_level)
        self.assertNotIn("__MACOSX", names)
        self.assertNotIn("dataset", names)


if __name__ == "__main__":
    unittest.main()
