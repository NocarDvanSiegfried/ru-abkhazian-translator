#!/usr/bin/env python3
"""
Optional back-translation (plan day 2): abkhaz monolingual -> synthetic Russian.

Requires GPU and NLLB weights. Not used in contest submission.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Back-translate ab-mono.txt to synthetic ru (optional, GPU)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("dataset/ab-mono.txt"),
        help="Monolingual Abkhaz lines",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/backtrans-ru.jsonl"),
    )
    parser.add_argument("--dry-run", action="store_true", help="Only validate paths")
    parser.add_argument("--limit", type=int, default=0, help="Max lines (0 = all)")
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"SKIP: monolingual file not found: {args.input}")
        print("Download from Yandex Disk (zadanie.md) and re-run.")
        raise SystemExit(0)

    if args.dry_run:
        line_count = sum(1 for _ in args.input.open(encoding="utf-8"))
        print(f"OK: {args.input} ({line_count} lines) -> would write {args.output}")
        raise SystemExit(0)

    print(
        "Full back-translation not enabled in repo skeleton.\n"
        "Implement with NLLB ab->ru in a GPU job, or use external MT.\n"
        "See plan.md day 2 and data/COMPLIANCE.md."
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
