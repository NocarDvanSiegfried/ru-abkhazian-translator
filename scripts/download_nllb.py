#!/usr/bin/env python3
"""Download NLLB checkpoint for local fine-tuning (not packed into contest zip)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from huggingface_hub import snapshot_download

from src.nllb_config import DEFAULT_NLLB_CHECKPOINT_DIR, DEFAULT_NLLB_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NLLB weights to checkpoints/")
    parser.add_argument("--model", default=DEFAULT_NLLB_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_NLLB_CHECKPOINT_DIR)
    args = parser.parse_args()

    path = snapshot_download(repo_id=args.model, local_dir=str(args.output))
    print(f"NLLB weights downloaded to: {path}")


if __name__ == "__main__":
    main()
