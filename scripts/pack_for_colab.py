#!/usr/bin/env python3
"""Create a zip for Colab upload (code + dataset, no weights/checkpoints)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

INCLUDE = (
    "Dockerfile",
    "solution.py",
    "download_weights.py",
    "requirements-train.txt",
    "requirements.txt",
    "Makefile",
    "scripts",
    "src",
    "dataset",
    "data/train-parallel.jsonl",
    "data/dev-holdout.json",
    "zadanie.md",
)

EXCLUDE_PARTS = {
    "weights",
    "checkpoints",
    "training",
    "node_modules",
    "__pycache__",
    ".git",
    "out",
    "submission.zip",
    "__MACOSX",
}


def should_skip(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & EXCLUDE_PARTS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "training" / "ru-abkhazian-colab.zip",
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in INCLUDE:
            path = _ROOT / item
            if path.is_file():
                zf.write(path, f"ru-abkhazian-translator/{path.relative_to(_ROOT).as_posix()}")
            elif path.is_dir():
                for file in path.rglob("*"):
                    if file.is_file() and not should_skip(file.relative_to(_ROOT)):
                        arc = f"ru-abkhazian-translator/{file.relative_to(_ROOT).as_posix()}"
                        zf.write(file, arc)

    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Created {args.output} ({size_mb:.1f} MB)")
    print("Upload to Colab: training/colab_finetune.ipynb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
