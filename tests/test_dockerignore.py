import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class DockerignoreTest(unittest.TestCase):
    def test_excludes_checkpoints_and_dataset(self) -> None:
        content = (ROOT / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn("checkpoints", content)
        self.assertIn("training", content)
        self.assertIn("dataset", content)
        self.assertIn("data", content)


if __name__ == "__main__":
    unittest.main()
