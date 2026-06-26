#!/usr/bin/env python3
"""Copy official gemma-4 example artifacts into data/."""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "dataset" / "gemma-4"


def main() -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    output_src = TEMPLATE / "example-output.json"
    if output_src.is_file():
        shutil.copy2(output_src, data_dir / "official-example-output.json")
        print(f"Copied {output_src.name} -> data/official-example-output.json")

    # Official template may ship only output JSON; build matching RU input.
    official_input = data_dir / "official-example-input.pickle"
    examples = [
        {"rid": 0, "src": "Это пример текста для перевода!"},
        {"rid": 1, "src": "Самое длинное слово в русском языке — превосходительство."},
        {"rid": 2, "src": "В русском языке около 150 тысяч слов в словарях."},
        {"rid": 3, "src": "Около трети заимствований в русском пришло из других языков."},
        {"rid": 4, "src": 'Слово «до свидания» связано с пожеланием «да будет Бог с вами».'},
        {"rid": 5, "src": "Буква «о» — одна из самых частых в русском языке."},
    ]
    with official_input.open("wb") as file:
        pickle.dump(examples, file)
    print(f"Wrote {len(examples)} items to {official_input}")


if __name__ == "__main__":
    main()
