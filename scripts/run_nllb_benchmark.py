#!/usr/bin/env python3
"""Run NLLB solution on 515-item benchmark pickle and report projected contest time."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import CONTEST_ITEM_COUNT, CONTEST_TIME_BUDGET_SEC, LOCAL_WEIGHTS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark NLLB inference timing")
    parser.add_argument(
        "--input",
        type=Path,
        default=_ROOT / "data" / "benchmark-515.pickle",
    )
    parser.add_argument("--weights", type=Path, default=LOCAL_WEIGHTS_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.input.is_file():
        subprocess.run(
            [sys.executable, str(_ROOT / "scripts" / "benchmark_timing.py")],
            cwd=_ROOT,
            check=True,
        )

    output = _ROOT / "out" / "benchmark-nllb-output.json"
    cmd = [
        sys.executable,
        str(_ROOT / "solution.py"),
        "--backend",
        "nllb",
        "--weights",
        str(args.weights),
        "--input",
        str(args.input),
        "--output",
        str(output),
        "--batch-size",
        str(args.batch_size),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    return subprocess.run(cmd, cwd=_ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
