import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.postprocess import clean_translation, cyrillic_ratio


class PostprocessTest(unittest.TestCase):
    def test_strips_preamble_ru(self) -> None:
        raw = "Вот перевод с русского на абхазский: Ари аиҭагаразы атекст ауп!"
        self.assertIn("аиҭагаразы", clean_translation(raw))

    def test_strips_thought_channel(self) -> None:
        raw = "<|channel>thought\nreasoning<channel|>Ари аиҭагаразы."
        self.assertEqual(clean_translation(raw), "Ари аиҭагаразы.")

    def test_cyrillic_ratio(self) -> None:
        self.assertGreater(cyrillic_ratio("Аҧсны"), 0.9)


if __name__ == "__main__":
    unittest.main()
