#!/usr/bin/env python3
"""Create data/example-input.pickle for local smoke tests."""

from __future__ import annotations

import pickle
from pathlib import Path

EXAMPLES = [
    {
        "rid": 0,
        "src": "Это пример текста для перевода!",
    },
    {
        "rid": 1,
        "src": "Абхазский язык использует кириллицу с особыми буквами.",
    },
    {
        "rid": 2,
        "src": "Я подожду тебя, Сара.",
    },
    {
        "rid": 3,
        "src": "2 Петра 3:9",
    },
    {
        "rid": 4,
        "src": "что? где? когда?",
    },
]


def main() -> None:
    output_path = Path(__file__).resolve().parent.parent / "data" / "example-input.pickle"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file:
        pickle.dump(EXAMPLES, file)
    print(f"Wrote {len(EXAMPLES)} examples to {output_path}")


if __name__ == "__main__":
    main()
