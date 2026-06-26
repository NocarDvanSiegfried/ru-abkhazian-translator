#!/usr/bin/env python3
"""Run NLLB solution.py logic on dev-holdout and compute BLEU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_HOLDOUT_PATH, LOCAL_WEIGHTS_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=LOCAL_WEIGHTS_DIR)
    parser.add_argument("--dev", type=Path, default=DEV_HOLDOUT_PATH)
    parser.add_argument("--output", type=Path, default=_ROOT / "out" / "nllb-dev-output.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import pickle

    with args.dev.open(encoding="utf-8") as file:
        dev_items = json.load(file)
    if args.limit is not None:
        dev_items = dev_items[: args.limit]

    pickle_path = _ROOT / "out" / "dev-input.pickle"
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    input_items = [{"rid": item["rid"], "src": item["src"]} for item in dev_items]
    with pickle_path.open("wb") as file:
        pickle.dump(input_items, file)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        args.output.write_text("[]", encoding="utf-8")

    run = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "solution.py"),
            "--backend",
            "nllb",
            "--input",
            str(pickle_path),
            "--output",
            str(args.output),
            "--weights",
            str(args.weights),
        ],
        cwd=_ROOT,
        check=False,
    )
    if run.returncode != 0:
        return run.returncode

    eval_run = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "eval_bleu.py"),
            "--hypothesis",
            str(args.output),
            "--reference",
            str(args.dev),
        ],
        cwd=_ROOT,
        check=False,
    )
    return eval_run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
