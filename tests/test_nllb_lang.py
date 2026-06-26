import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.nllb_config import SRC_LANG_CODE, TGT_LANG_CODE
from src.nllb_lang import (
    build_support_report,
    is_nllb_builtin_lang,
    needs_lang_extension,
)


class NllbLangTest(unittest.TestCase):
    def test_rus_is_builtin(self) -> None:
        self.assertTrue(is_nllb_builtin_lang(SRC_LANG_CODE))

    def test_abk_needs_extension(self) -> None:
        self.assertFalse(is_nllb_builtin_lang(TGT_LANG_CODE))
        self.assertTrue(needs_lang_extension(TGT_LANG_CODE))

    def test_support_report(self) -> None:
        report = build_support_report([SRC_LANG_CODE, TGT_LANG_CODE])
        self.assertTrue(report["extension_required"])
        self.assertTrue(report["lang_codes"][SRC_LANG_CODE]["builtin"])
        self.assertTrue(report["lang_codes"][TGT_LANG_CODE]["needs_extension"])


if __name__ == "__main__":
    unittest.main()
