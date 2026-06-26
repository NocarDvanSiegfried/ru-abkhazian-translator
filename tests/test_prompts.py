import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prompts import build_translation_messages


class PromptsTest(unittest.TestCase):
    def test_messages_structure(self) -> None:
        messages = build_translation_messages("Тест")
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Тест", messages[1]["content"])
        self.assertIn("абхаз", messages[0]["content"].lower())


if __name__ == "__main__":
    unittest.main()
