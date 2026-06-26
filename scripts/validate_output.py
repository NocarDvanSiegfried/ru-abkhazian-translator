#!/usr/bin/env python3
"""Validate output.json against input.pickle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.io_utils import load_input_items, validate_input_items, validate_output_items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    input_items = load_input_items(args.input)
    validate_input_items(input_items)

    with args.output.open(encoding="utf-8-sig") as file:
        output_items = json.load(file)

    validate_output_items(output_items, input_items)
    print(f"OK: {len(output_items)} items validated")


if __name__ == "__main__":
    main()
