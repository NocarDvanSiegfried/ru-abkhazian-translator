#!/usr/bin/env python3
"""Compare dev-holdout BLEU: copy baseline vs NLLB."""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_COPY_BASELINE_PATH, DEV_HOLDOUT_PATH, LOCAL_WEIGHTS_DIR


def run_bleu(hypothesis: Path, reference: Path) -> float | None:
    completed = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "eval_bleu.py"),
            "--hypothesis",
            str(hypothesis),
            "--reference",
            str(reference),
        ],
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        return None
    for line in completed.stdout.splitlines():
        if line.startswith("Mean sentence BLEU:"):
            return float(line.split(":")[1].strip())
    return None


def build_dev_pickle(dev_path: Path, limit: int | None) -> Path:
    with dev_path.open(encoding="utf-8") as file:
        dev_items = json.load(file)
    if limit is not None:
        dev_items = dev_items[:limit]
    pickle_path = _ROOT / "out" / "dev-input.pickle"
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    input_items = [{"rid": item["rid"], "src": item["src"]} for item in dev_items]
    with pickle_path.open("wb") as file:
        pickle.dump(input_items, file)
    return pickle_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare dev BLEU across baselines")
    parser.add_argument("--dev", type=Path, default=DEV_HOLDOUT_PATH)
    parser.add_argument("--weights", type=Path, default=LOCAL_WEIGHTS_DIR)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    print(f"Dev reference: {args.dev} (limit={args.limit})")
    print("-" * 48)

    if DEV_COPY_BASELINE_PATH.is_file():
        score = run_bleu(DEV_COPY_BASELINE_PATH, args.dev)
        print(f"copy-src baseline: {score:.2f}" if score is not None else "copy-src baseline: n/a")

    pickle_path = build_dev_pickle(args.dev, args.limit)
    output = _ROOT / "out" / "compare-nllb-dev.json"
    run = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "solution.py"),
            "--backend",
            "nllb",
            "--weights",
            str(args.weights),
            "--input",
            str(pickle_path),
            "--output",
            str(output),
        ],
        cwd=_ROOT,
        check=False,
    )
    if run.returncode != 0:
        print("nllb solution: failed")
        return run.returncode

    score = run_bleu(output, args.dev)
    print(f"nllb fine-tuned:  {score:.2f}" if score is not None else "nllb fine-tuned:  n/a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
