#!/usr/bin/env python3
"""Zero-shot (pre-finetune) NLLB RU→AB on dev holdout sample."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_HOLDOUT_PATH
from src.nllb_config import DEFAULT_NLLB_MODEL, PROBE_SAMPLE_SIZE
from src.nllb_inference import load_nllb_model_and_tokenizer, translate_batch_ru_to_ab


def load_dev_sample(path: Path, sample_size: int, seed: int) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        items = json.load(file)
    rng = random.Random(seed)
    if sample_size >= len(items):
        return items
    indices = rng.sample(range(len(items)), sample_size)
    return [items[index] for index in sorted(indices)]


def main() -> int:
    parser = argparse.ArgumentParser(description="NLLB zero-shot probe on dev holdout")
    parser.add_argument("--model", default=DEFAULT_NLLB_MODEL)
    parser.add_argument("--dev", type=Path, default=DEV_HOLDOUT_PATH)
    parser.add_argument("--sample-size", type=int, default=PROBE_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "out" / "nllb-zeroshot-dev.json",
    )
    parser.add_argument("--skip-bleu", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--no-extend", action="store_true")
    args = parser.parse_args()

    if not args.dev.is_file():
        print(f"ERROR: {args.dev} missing. Run prepare_parallel.py first.", file=sys.stderr)
        return 1

    sample = load_dev_sample(args.dev, args.sample_size, args.seed)
    print(f"Loaded {len(sample)} dev items from {args.dev}")

    started = time.perf_counter()
    model, tokenizer, device, extension = load_nllb_model_and_tokenizer(
        args.model,
        extend_abkhazian=not args.no_extend,
        local_files_only=args.local_only,
    )
    load_sec = time.perf_counter() - started
    print(f"Model loaded in {load_sec:.1f}s on {device}")
    if extension:
        print(f"Extension: {extension}")

    hypotheses: list[dict] = []
    infer_started = time.perf_counter()
    for offset in range(0, len(sample), args.batch_size):
        batch = sample[offset : offset + args.batch_size]
        translations = translate_batch_ru_to_ab(
            model,
            tokenizer,
            [item["src"] for item in batch],
            device=device,
        )
        for item, translation in zip(batch, translations, strict=True):
            hypotheses.append({"rid": item["rid"], "translation": translation})
        print(f"  translated {min(offset + args.batch_size, len(sample))}/{len(sample)}")

    infer_sec = time.perf_counter() - infer_started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(hypotheses, file, ensure_ascii=False)

    print(f"Wrote {len(hypotheses)} hypotheses to {args.output}")
    print(f"Inference: {infer_sec:.1f}s ({infer_sec / len(sample):.2f}s per item)")

    if not args.skip_bleu:
        result = subprocess.run(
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
        return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
