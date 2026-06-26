import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_prep import (
    ParallelPair,
    analyze_corpus,
    dedupe_pairs,
    filter_length_outliers,
    is_valid_pair,
    length_bucket,
    normalize_text,
    pairs_to_eval_json,
    stratified_dev_split,
)


class DatasetPrepTest(unittest.TestCase):
    def test_normalize_quotes_and_whitespace(self) -> None:
        self.assertEqual(normalize_text('  "Привет"  '), "Привет")
        self.assertEqual(normalize_text("«текст»"), "текст")

    def test_valid_pair_requires_abkhaz_markers(self) -> None:
        ok, _ = is_valid_pair(
            ParallelPair(ru="Привет мир", ab="Бзиа рахьа иҟоу ауп")
        )
        self.assertTrue(ok)

    def test_valid_pair_accepts_contest_alphabet_letter(self) -> None:
        ok, _ = is_valid_pair(ParallelPair(ru="тест", ab="џаҩ"))
        self.assertTrue(ok)

        bad, reason = is_valid_pair(ParallelPair(ru="Тест", ab="Тест"))
        self.assertFalse(bad)
        self.assertIn("abkhaz", reason.lower())

    def test_rejects_empty_and_corrupted(self) -> None:
        bad, reason = is_valid_pair(ParallelPair(ru="", ab="Аб"))
        self.assertFalse(bad)
        self.assertIn("empty", reason.lower())

        bad2, _ = is_valid_pair(ParallelPair(ru="Текст", ab="Иегов\ufffd ауаа"))
        self.assertFalse(bad2)

    def test_dedupe_by_ru(self) -> None:
        pairs = [
            ParallelPair("Один", "Аб1"),
            ParallelPair("Один", "Аб2"),
            ParallelPair("Два", "Аб3"),
        ]
        deduped = dedupe_pairs(pairs)
        self.assertEqual(len(deduped), 2)

    def test_stratified_split_sizes(self) -> None:
        pairs = [
            ParallelPair(f"RU {index}", f"AB {index} аҿы")
            for index in range(100)
        ]
        train, dev = stratified_dev_split(pairs, dev_size=20, seed=42)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(dev), 20)

    def test_filter_length_outliers(self) -> None:
        pairs = [
            ParallelPair("кратко", "аҿы"),
            ParallelPair("x" * 100, "y" * 500 + " аҿы"),
        ]
        kept = filter_length_outliers(pairs, max_ratio=4.0)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].ru, "кратко")

    def test_length_bucket_contest_like(self) -> None:
        self.assertEqual(length_bucket(50), "short")
        self.assertEqual(length_bucket(78), "medium")
        self.assertEqual(length_bucket(120), "long")
        self.assertEqual(length_bucket(200), "very_long")

    def test_pairs_to_eval_json(self) -> None:
        items = pairs_to_eval_json(
            [ParallelPair("RU", "AB аҿы")],
            start_rid=10,
        )
        self.assertEqual(items[0]["rid"], 10)
        self.assertEqual(items[0]["src"], "RU")
        self.assertEqual(items[0]["translation"], "AB аҿы")

    def test_analyze_corpus_keys(self) -> None:
        stats = analyze_corpus([ParallelPair("Иисус сказал", "Иисус иҳәо")])
        self.assertIn("count", stats)
        self.assertIn("ru_length", stats)
        self.assertIn("religious_fraction", stats)


if __name__ == "__main__":
    unittest.main()
