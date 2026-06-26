#!/usr/bin/env python3
"""Evaluate hypothesis JSON against dev-holdout (mean sentence BLEU)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE = _ROOT / "data" / "dev-holdout.json"
DEFAULT_COPY_BASELINE = _ROOT / "data" / "dev-copy-baseline.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="BLEU on dev holdout")
    parser.add_argument(
        "--hypothesis",
        type=Path,
        default=None,
        help="Hypothesis JSON (default: copy-baseline sanity check)",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
    )
    parser.add_argument("--report-per-item", action="store_true")
    args = parser.parse_args()

    hypothesis = args.hypothesis or DEFAULT_COPY_BASELINE
    if not hypothesis.is_file():
        print(
            f"ERROR: {hypothesis} not found. Run: python scripts/prepare_parallel.py",
            file=sys.stderr,
        )
        return 1
    if not args.reference.is_file():
        print(
            f"ERROR: {args.reference} not found. Run: python scripts/prepare_parallel.py",
            file=sys.stderr,
        )
        return 1

    command = [
        sys.executable,
        str(_ROOT / "scripts" / "eval_bleu.py"),
        "--hypothesis",
        str(hypothesis),
        "--reference",
        str(args.reference),
    ]
    if args.report_per_item:
        command.append("--report-per-item")

    result = subprocess.run(command, cwd=_ROOT, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
