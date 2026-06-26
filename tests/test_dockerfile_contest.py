import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

YANDEX_BASE_PATTERN = re.compile(r"FROM\s+cr\.yandex/.+/pytorch/pytorch:")
COPY_ALL_PATTERN = re.compile(r"^\s*COPY\s+\.\s+\.", re.MULTILINE)
ENTRYPOINT_PATTERN = re.compile(r'ENTRYPOINT\s+\["python3",\s*"solution\.py"\]')


class DockerfileContestTest(unittest.TestCase):
    def test_dockerfile_matches_official_template(self) -> None:
        content = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(content, YANDEX_BASE_PATTERN)
        self.assertRegex(content, COPY_ALL_PATTERN)
        self.assertRegex(content, ENTRYPOINT_PATTERN)
        self.assertNotIn("nvidia/cuda:", content)
        self.assertNotIn("build-essential", content)


if __name__ == "__main__":
    unittest.main()
