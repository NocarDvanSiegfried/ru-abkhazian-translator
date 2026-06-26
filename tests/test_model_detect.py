import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_detect import BACKEND_GEMMA, BACKEND_NLLB, detect_backend


class ModelDetectTest(unittest.TestCase):
    def test_detect_nllb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"model_type": "m2m_100", "architectures": ["M2M100ForConditionalGeneration"]}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(detect_backend(root), BACKEND_NLLB)

    def test_detect_gemma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"model_type": "gemma", "architectures": ["GemmaForCausalLM"]}
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (root / "processor_config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(detect_backend(root), BACKEND_GEMMA)

    def test_marker_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_backend.json").write_text(
                json.dumps({"backend": "nllb"}),
                encoding="utf-8",
            )
            self.assertEqual(detect_backend(root), BACKEND_NLLB)


if __name__ == "__main__":
    unittest.main()
