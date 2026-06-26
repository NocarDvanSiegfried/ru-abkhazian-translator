#!/usr/bin/env python3
"""Copy fine-tuned NLLB checkpoint into ./weights for contest submission."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.nllb_config import DEFAULT_FINETUNED_DIR
from src.submission_pack import export_nllb_weights_dir


def copy_checkpoint(source: Path, destination: Path) -> None:
    export_nllb_weights_dir(source, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export NLLB checkpoint to weights/")
    parser.add_argument("--source", type=Path, default=DEFAULT_FINETUNED_DIR)
    parser.add_argument("--destination", type=Path, default=_ROOT / "weights")
    args = parser.parse_args()

    if not args.source.is_dir():
        print(f"ERROR: checkpoint not found: {args.source}", file=sys.stderr)
        print("Run: python scripts/train_nllb.py", file=sys.stderr)
        return 1

    required = ("config.json", "model.safetensors", "tokenizer.json")
    missing = [name for name in required if not (args.source / name).is_file()]
    if missing:
        print(f"ERROR: checkpoint missing files: {missing}", file=sys.stderr)
        return 1

    copy_checkpoint(args.source, args.destination)
    print(f"Exported {args.source} -> {args.destination}")
    print("Backend marker: weights/model_backend.json (nllb)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
