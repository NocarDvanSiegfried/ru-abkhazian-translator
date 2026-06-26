import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.submission_pack import (
    collect_pack_files,
    should_exclude_pack_path,
    validate_weights_files,
    validate_zip_entry_names,
)


class SubmissionPackTest(unittest.TestCase):
    def test_flat_zip_layout_ok(self) -> None:
        names = ["Dockerfile", "solution.py", "src/config.py", "weights/model.safetensors"]
        self.assertEqual(validate_zip_entry_names(names), [])

    def test_detects_double_wrapper(self) -> None:
        names = ["my-solution/my-solution/Dockerfile"]
        errors = validate_zip_entry_names(names)
        self.assertTrue(any("double" in error.lower() for error in errors))

    def test_validate_weights_files_missing(self) -> None:
        errors, warnings = validate_weights_files(ROOT / "missing-weights-dir")
        self.assertTrue(errors)
        self.assertFalse(warnings)

    def test_pack_excludes_dataset(self) -> None:
        archive_names = [name for _, name in collect_pack_files(ROOT)]
        self.assertFalse(any(name.startswith("dataset/") for name in archive_names))

    def test_excludes_cache(self) -> None:
        self.assertTrue(should_exclude_pack_path("weights/.cache/huggingface/foo"))


if __name__ == "__main__":
    unittest.main()
