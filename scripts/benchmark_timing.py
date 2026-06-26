#!/usr/bin/env python3
"""Build a 515-item pickle from example input for contest timing estimates."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import CONTEST_ITEM_COUNT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/example-input.pickle"),
        help="Pickle with at least one {rid, src} item",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmark-515.pickle"),
    )
    parser.add_argument("--count", type=int, default=CONTEST_ITEM_COUNT)
    args = parser.parse_args()

    with args.source.open("rb") as file:
        seed = pickle.load(file)
    if not seed:
        raise ValueError(f"Empty input: {args.source}")

    items = []
    for index in range(args.count):
        template = seed[index % len(seed)]
        items.append({"rid": index, "src": template["src"]})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump(items, file)
    print(f"Wrote {len(items)} items to {args.output}")


if __name__ == "__main__":
    main()
