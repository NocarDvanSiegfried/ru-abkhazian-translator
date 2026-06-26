import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    CONTEST_ITEM_COUNT,
    CONTEST_TIME_BUDGET_SEC,
    DEV_HOLDOUT_PATH,
    LOCAL_INPUT_PATH,
    PARALLEL_CSV_PATH,
)


class ConfigTest(unittest.TestCase):
    def test_contest_limits(self) -> None:
        self.assertEqual(CONTEST_ITEM_COUNT, 515)
        self.assertEqual(CONTEST_TIME_BUDGET_SEC, 1800)

    def test_local_input_path(self) -> None:
        self.assertEqual(LOCAL_INPUT_PATH.name, "example-input.pickle")
        self.assertEqual(LOCAL_INPUT_PATH.parent.name, "data")

    def test_dataset_paths(self) -> None:
        self.assertEqual(DEV_HOLDOUT_PATH.name, "dev-holdout.json")
        self.assertEqual(PARALLEL_CSV_PATH.name, "ab-ru-parallel.csv")


if __name__ == "__main__":
    unittest.main()
