import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.io_utils import remove_tree_or_junction


class IoUtilsTest(unittest.TestCase):
    def test_remove_tree_or_junction_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.txt"
            path.write_text("x", encoding="utf-8")
            remove_tree_or_junction(path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
