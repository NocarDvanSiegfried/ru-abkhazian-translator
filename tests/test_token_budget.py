import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MAX_NEW_TOKENS_CAP
from src.token_budget import estimate_max_new_tokens


class TokenBudgetTest(unittest.TestCase):
    def test_caps_long_source(self) -> None:
        src = " ".join(["слово"] * 500)
        self.assertLessEqual(estimate_max_new_tokens(src), MAX_NEW_TOKENS_CAP)

    def test_override(self) -> None:
        self.assertEqual(estimate_max_new_tokens("тест", override=128), 128)


if __name__ == "__main__":
    unittest.main()
