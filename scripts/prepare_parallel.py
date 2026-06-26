#!/usr/bin/env python3
"""Prepare train/dev splits from dataset/ab-ru-parallel.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dataset_prep import (
    DEFAULT_DEV_SIZE,
    copy_baseline_hypothesis,
    pairs_to_eval_json,
    prepare_parallel_corpus,
    write_json,
    write_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dev holdout and train jsonl")
    parser.add_argument(
        "--csv",
        type=Path,
        default=_ROOT / "dataset" / "ab-ru-parallel.csv",
    )
    parser.add_argument("--dev-size", type=int, default=DEFAULT_DEV_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_ROOT / "data",
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        print(f"ERROR: CSV not found: {args.csv}", file=sys.stderr)
        return 1

    train, dev, stats, corpus_stats = prepare_parallel_corpus(
        args.csv,
        dev_size=args.dev_size,
        seed=args.seed,
    )

    data_dir = args.data_dir
    dev_json = pairs_to_eval_json(dev, start_rid=0)
    write_json(data_dir / "dev-holdout.json", dev_json)
    write_jsonl(data_dir / "train-parallel.jsonl", train)
    write_json(data_dir / "corpus-stats.json", corpus_stats)

    copy_hyp = copy_baseline_hypothesis(dev_json)
    write_json(data_dir / "dev-copy-baseline.json", copy_hyp)

    print(f"CSV: {args.csv}")
    print(f"Raw rows: {stats.raw_rows}")
    print(f"Valid: {stats.valid_rows}")
    print(f"Deduped: {stats.deduped_rows}")
    print(f"Train: {len(train)} -> {data_dir / 'train-parallel.jsonl'}")
    print(f"Dev: {len(dev)} -> {data_dir / 'dev-holdout.json'}")
    if stats.rejected:
        print("Rejected:")
        for reason, count in stats.rejected.most_common():
            print(f"  {reason}: {count}")
    print(f"Stats: {data_dir / 'corpus-stats.json'}")
    print(f"Copy baseline hypotheses: {data_dir / 'dev-copy-baseline.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
