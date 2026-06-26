#!/usr/bin/env python3
"""Check NLLB tokenizer for rus_Cyrl / abk_Cyrl and write probe report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.nllb_config import DEFAULT_NLLB_MODEL, SRC_LANG_CODE, TGT_LANG_CODE
from src.nllb_lang import build_support_report, resolve_lang_token_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe NLLB language code support")
    parser.add_argument("--model", default=DEFAULT_NLLB_MODEL)
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "data" / "nllb-probe-report.json",
    )
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_only,
    )

    report = build_support_report([SRC_LANG_CODE, TGT_LANG_CODE])
    report["model"] = args.model
    report["tokenizer_vocab_size"] = len(tokenizer)
    report["token_ids"] = {
        SRC_LANG_CODE: resolve_lang_token_id(tokenizer, SRC_LANG_CODE),
        TGT_LANG_CODE: resolve_lang_token_id(tokenizer, TGT_LANG_CODE),
    }
    report["decision"] = {
        "primary_model": "facebook/nllb-200-distilled-600M",
        "alternate_model": "facebook/nllb-200-distilled-1.3B",
        "action": "extend_tokenizer_with_abk_Cyrl_then_finetune",
        "rationale": (
            "rus_Cyrl is built-in; abk_Cyrl is absent from FLORES-200 — "
            "add language token, resize embeddings, seed from rus_Cyrl, "
            "then Seq2Seq fine-tune on ab-ru-parallel.csv."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
