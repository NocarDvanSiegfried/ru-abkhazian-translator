import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.submission_pack import detect_weights_backend, validate_weights_files


class SubmissionPackNllbTest(unittest.TestCase):
    def test_detect_nllb_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"model_type": "m2m_100"}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(detect_weights_backend(root), "nllb")

    def test_nllb_required_files_without_processor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_backend.json").write_text(
                json.dumps({"backend": "nllb"}),
                encoding="utf-8",
            )
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                (root / name).write_text("{}", encoding="utf-8")
            (root / "model.safetensors").write_bytes(b"x" * 600_000_000)
            errors, warnings = validate_weights_files(root)
            self.assertEqual(errors, [])
            self.assertTrue(any("sentencepiece" in warning.lower() for warning in warnings))


if __name__ == "__main__":
    unittest.main()
