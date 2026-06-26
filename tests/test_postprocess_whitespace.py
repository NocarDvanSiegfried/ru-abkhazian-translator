import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.postprocess import normalize_abkhaz_whitespace


class PostprocessWhitespaceTest(unittest.TestCase):
    def test_collapses_spaces(self) -> None:
        self.assertEqual(normalize_abkhaz_whitespace("а  б   в"), "а б в")

    def test_preserves_abkhaz_letters(self) -> None:
        text = "Алашара аҧсуа бызшәа!"
        self.assertEqual(normalize_abkhaz_whitespace(text), text)


if __name__ == "__main__":
    unittest.main()
