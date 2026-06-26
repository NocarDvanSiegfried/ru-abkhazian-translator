import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nllb_inference_utils import (
    batch_items_by_source_length,
    compute_max_new_tokens,
    estimate_source_token_count,
)


class NllbInferenceUtilsTest(unittest.TestCase):
    def test_compute_max_new_tokens_short(self) -> None:
        self.assertEqual(compute_max_new_tokens(10), 62)

    def test_compute_max_new_tokens_caps_at_256(self) -> None:
        self.assertEqual(compute_max_new_tokens(200), 256)

    def test_compute_max_new_tokens_minimum(self) -> None:
        self.assertGreaterEqual(compute_max_new_tokens(1), 32)

    def test_estimate_source_token_count(self) -> None:
        self.assertGreater(estimate_source_token_count("Привет мир"), 0)

    def test_batch_items_groups_similar_lengths(self) -> None:
        items = [
            {"rid": 0, "src": "a" * 10},
            {"rid": 1, "src": "b" * 12},
            {"rid": 2, "src": "c" * 200},
            {"rid": 3, "src": "d" * 190},
        ]
        batches = batch_items_by_source_length(items, batch_size=2)
        self.assertEqual(len(batches), 2)
        batch_lens = [[len(item["src"]) for item in batch] for batch in batches]
        self.assertLess(max(batch_lens[0]), max(batch_lens[1]))


if __name__ == "__main__":
    unittest.main()
