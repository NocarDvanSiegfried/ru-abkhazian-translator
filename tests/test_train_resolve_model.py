"""Train script uses local weights when available."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_nllb import resolve_train_model
from src.nllb_config import DEFAULT_NLLB_MODEL, NLLB_MODEL_1_3B


class TrainResolveModelTest(unittest.TestCase):
    def test_prefers_local_weights_dir(self) -> None:
        weights = ROOT / "weights"
        if not (weights / "config.json").is_file():
            self.skipTest("weights/config.json missing")
        path, local_only = resolve_train_model(DEFAULT_NLLB_MODEL)
        self.assertTrue(local_only)
        self.assertEqual(Path(path).resolve(), weights.resolve())

    def test_non_default_hf_id_stays_remote(self) -> None:
        path, local_only = resolve_train_model(NLLB_MODEL_1_3B)
        self.assertEqual(path, NLLB_MODEL_1_3B)
        self.assertFalse(local_only)

    def test_explicit_local_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path, local_only = resolve_train_model(temp_dir)
        self.assertEqual(path, temp_dir)
        self.assertTrue(local_only)


if __name__ == "__main__":
    unittest.main()
