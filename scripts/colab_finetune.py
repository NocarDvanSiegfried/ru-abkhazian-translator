#!/usr/bin/env python3
"""
One-shot GPU fine-tune for Google Colab / cloud GPU.

Usage (Colab cell):
  !python scripts/colab_finetune.py

Requires: CUDA, prepare_parallel.py already run, requirements-train.txt installed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA required. In Colab: Runtime -> Change runtime type -> GPU", file=sys.stderr)
        return 1

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    steps = [
        [sys.executable, "scripts/prepare_parallel.py"],
        [
            sys.executable,
            "scripts/train_nllb.py",
            "--epochs",
            "3",
            "--batch-size",
            "8",
            "--skip-eval",
            "--export-weights",
        ],
        [sys.executable, "scripts/eval_nllb_dev.py", "--limit", "500"],
    ]

    for cmd in steps:
        print("\n>>>", " ".join(cmd))
        result = subprocess.run(cmd, cwd=_ROOT, check=False)
        if result.returncode != 0:
            return result.returncode

    print("\nOK: weights/ exported. Zip weights/ and download, then locally: make repackage-after-train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
