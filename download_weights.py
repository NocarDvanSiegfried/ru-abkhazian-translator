"""Download NLLB-600M into ./weights with abk_Cyrl extension for contest submission."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from huggingface_hub import snapshot_download

from src.model_detect import BACKEND_NLLB
from src.nllb_config import DEFAULT_NLLB_MODEL
from src.nllb_extend import extend_for_abkhazian
from src.nllb_lang import resolve_lang_token_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NLLB weights to ./weights")
    parser.add_argument("--model", default=DEFAULT_NLLB_MODEL)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    parser.add_argument("--extend-only", action="store_true", help="Extend existing weights in output dir")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    if not args.extend_only:
        snapshot_download(repo_id=args.model, local_dir=str(args.output))

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.output, local_files_only=not args.extend_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.output, local_files_only=not args.extend_only)

    if resolve_lang_token_id(tokenizer, "abk_Cyrl") is None:
        info = extend_for_abkhazian(tokenizer, model)
        print(f"Extended Abkhazian language token: {info}")

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    marker = {"backend": BACKEND_NLLB, "model": args.model, "finetuned": False}
    with (args.output / "model_backend.json").open("w", encoding="utf-8") as file:
        json.dump(marker, file, ensure_ascii=False, indent=2)

    print(f"NLLB weights ready in: {args.output.resolve()}")


if __name__ == "__main__":
    main()
