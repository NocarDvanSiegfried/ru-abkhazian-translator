#!/usr/bin/env python3
"""Contest entrypoint: read input.pickle, write output.json."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import (
    CONTEST_ITEM_COUNT,
    CONTEST_TIME_BUDGET_SEC,
    DEFAULT_INFERENCE_BATCH_SIZE,
    INPUT_PATH,
    LOCAL_INPUT_PATH,
    LOCAL_OUTPUT_DIR,
    LOCAL_WEIGHTS_DIR,
    OUTPUT_PATH,
    WEIGHTS_DIR,
)
from src.io_utils import (
    load_input_items,
    validate_input_items,
    validate_output_items,
    write_output_items,
)
from src.model_detect import BACKEND_GEMMA, BACKEND_NLLB, detect_backend


def _first_existing_path(*candidates: Path) -> Path | None:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def bootstrap_workspace() -> None:
    workspace = Path("/workspace")
    cwd = Path.cwd()
    print(f"cwd={cwd.resolve()}")
    if workspace.is_dir():
        names = sorted(entry.name for entry in workspace.iterdir())
        print(f"/workspace contents ({len(names)}): {names}")
    for label, candidate in (
        ("weights", Path("weights")),
        ("/workspace/weights", WEIGHTS_DIR),
    ):
        if candidate.is_dir():
            files = sorted(child.name for child in candidate.iterdir() if child.is_file())
            print(f"{label} files: {files[:12]}{'...' if len(files) > 12 else ''}")


def resolve_paths(
    input_path: Path | None,
    output_path: Path | None,
    weights_dir: Path | None,
) -> tuple[Path, Path, Path]:
    resolved_input = input_path or _first_existing_path(
        Path("input.pickle"),
        INPUT_PATH,
        LOCAL_INPUT_PATH,
    )
    if resolved_input is None:
        resolved_input = INPUT_PATH

    resolved_output = output_path or _first_existing_path(
        Path("output.json"),
        OUTPUT_PATH,
        LOCAL_OUTPUT_DIR / "output.json",
    )
    if resolved_output is None:
        resolved_output = OUTPUT_PATH

    resolved_weights = weights_dir or _first_existing_path(
        Path("weights"),
        WEIGHTS_DIR,
        LOCAL_WEIGHTS_DIR,
    )
    if resolved_weights is None:
        resolved_weights = WEIGHTS_DIR

    return resolved_input, resolved_output, resolved_weights


def resolve_backend(weights_dir: Path, override: str | None) -> str:
    if override:
        return override.lower()
    env_backend = os.environ.get("TRANSLATOR_BACKEND", "").strip().lower()
    if env_backend in {BACKEND_NLLB, BACKEND_GEMMA}:
        return env_backend
    return detect_backend(weights_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RU→AB contest translator")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--backend", choices=[BACKEND_NLLB, BACKEND_GEMMA], default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_INFERENCE_BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    bootstrap_workspace()
    input_path, output_path, weights_dir = resolve_paths(args.input, args.output, args.weights)

    if not weights_dir.is_dir():
        print(f"Weights directory not found: {weights_dir}", file=sys.stderr)
        return 1
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 1

    backend = resolve_backend(weights_dir, args.backend)
    print(f"Backend: {backend}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")

    input_items = load_input_items(input_path)
    validate_input_items(input_items)
    if args.limit is not None:
        input_items = input_items[: args.limit]
    print(f"Loaded {len(input_items)} items")

    started = time.perf_counter()
    if backend == BACKEND_NLLB:
        import torch
        from src.nllb_translator import NllbTranslator, log_model_info

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log_model_info(weights_dir, device)
        translator = NllbTranslator(
            weights_dir,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens or 256,
        )
        translation_results = translator.translate_batch(input_items)
    else:
        from src.translator import GemmaTranslator, log_model_info

        log_model_info(weights_dir)
        translator = GemmaTranslator(weights_dir)
        translation_results = translator.translate_batch(
            input_items,
            max_new_tokens=args.max_new_tokens,
            refine=False,
        )

    total_sec = time.perf_counter() - started
    output_items = [
        {"rid": result.rid, "translation": result.translation}
        for result in translation_results
    ]
    validate_output_items(output_items, input_items)
    write_output_items(output_path, output_items)

    per_item_avg = total_sec / max(len(translation_results), 1)
    projected_515 = per_item_avg * CONTEST_ITEM_COUNT
    print(f"Done in {total_sec:.1f}s ({per_item_avg:.2f}s per item)")
    print(
        f"Projected time for {CONTEST_ITEM_COUNT} items: {projected_515:.0f}s "
        f"(budget {CONTEST_TIME_BUDGET_SEC}s)"
    )
    if projected_515 > CONTEST_TIME_BUDGET_SEC:
        print("WARN: projected runtime exceeds 30 min contest limit", file=sys.stderr)
    print(f"Wrote {len(output_items)} translations to {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        import traceback

        print(f"Fatal error: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1) from exc
