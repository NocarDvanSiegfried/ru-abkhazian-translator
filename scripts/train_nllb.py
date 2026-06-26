#!/usr/bin/env python3
"""Fine-tune NLLB-200 for RU↔AB (bidirectional) on train-parallel.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import DEV_HOLDOUT_PATH, LOCAL_WEIGHTS_DIR, TRAIN_PARALLEL_PATH
from src.nllb_config import (
    DEFAULT_FINETUNED_DIR,
    DEFAULT_NLLB_MODEL,
    SRC_LANG_CODE,
    TGT_LANG_CODE,
    TRAIN_BIDIRECTIONAL_PROB,
    TRAIN_EVAL_STEPS,
    TRAIN_FP16,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
    TRAIN_LABEL_SMOOTHING,
    TRAIN_LEARNING_RATE,
    TRAIN_LOGGING_STEPS,
    TRAIN_MAX_SOURCE_LENGTH,
    TRAIN_MAX_TARGET_LENGTH,
    TRAIN_NUM_EPOCHS,
    TRAIN_PER_DEVICE_BATCH_SIZE,
    TRAIN_SAVE_TOTAL_LIMIT,
    TRAIN_WARMUP_RATIO,
    TRAIN_WEIGHT_DECAY,
)
from src.nllb_extend import extend_for_abkhazian
from src.nllb_lang import resolve_lang_token_id
from src.submission_pack import export_nllb_weights_dir


def resolve_train_model(model_arg: str) -> tuple[str, bool]:
    """Prefer local weights/ when present; avoid HF download on dry-run/smoke."""
    if model_arg != DEFAULT_NLLB_MODEL:
        local_only = Path(model_arg).is_dir()
        return model_arg, local_only
    if (LOCAL_WEIGHTS_DIR / "config.json").is_file():
        return str(LOCAL_WEIGHTS_DIR), True
    return model_arg, False


def build_training_rows(pairs: list[dict[str, str]]) -> list[dict[str, str]]:
    def _map_direction(row: dict[str, str], *, ru_to_ab: bool) -> dict[str, str]:
        if ru_to_ab:
            return {
                "src": row["ru"],
                "tgt": row["ab"],
                "src_lang": SRC_LANG_CODE,
                "tgt_lang": TGT_LANG_CODE,
            }
        return {
            "src": row["ab"],
            "tgt": row["ru"],
            "src_lang": TGT_LANG_CODE,
            "tgt_lang": SRC_LANG_CODE,
        }

    rows: list[dict[str, str]] = []
    for pair in pairs:
        rows.append(_map_direction(pair, ru_to_ab=True))
        if TRAIN_BIDIRECTIONAL_PROB > 0:
            rows.append(_map_direction(pair, ru_to_ab=False))
    return rows


def tokenize_dataset(rows: list[dict[str, str]], tokenizer):
    from datasets import Dataset

    dataset = Dataset.from_list(rows)

    def preprocess(batch: dict[str, list]) -> dict[str, list]:
        input_ids: list[list[int]] = []
        labels: list[list[int]] = []
        for index, source in enumerate(batch["src"]):
            src_lang = batch["src_lang"][index]
            target = batch["tgt"][index]
            tokenizer.src_lang = src_lang
            if hasattr(tokenizer, "set_src_lang_special_tokens"):
                tokenizer.set_src_lang_special_tokens(src_lang)
            encoded = tokenizer(
                source,
                text_target=target,
                max_length=TRAIN_MAX_SOURCE_LENGTH,
                truncation=True,
            )
            input_ids.append(encoded["input_ids"])
            labels.append(encoded["labels"])
        return {"input_ids": input_ids, "labels": labels}

    return dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )


def load_train_pairs(path: Path, limit: int | None) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            pairs.append({"ru": row["ru"], "ab": row["ab"]})
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def load_dev_pairs(path: Path, limit: int | None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        items = json.load(file)
    pairs = [{"ru": item["src"], "ab": item["translation"]} for item in items]
    if limit is not None:
        return pairs[:limit]
    return pairs


def make_compute_metrics(tokenizer):
    import numpy as np
    from sacrebleu.metrics import BLEU

    bleu = BLEU(effective_order=True)

    def compute_metrics(eval_preds):
        predictions, labels = eval_preds
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        pad_id = tokenizer.pad_token_id or 0
        predictions = np.where(predictions < 0, pad_id, predictions)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, pad_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        scores = [
            bleu.sentence_score(pred.strip(), [label.strip()]).score
            for pred, label in zip(decoded_preds, decoded_labels, strict=True)
            if label.strip()
        ]
        mean_bleu = float(sum(scores) / max(len(scores), 1))
        return {"mean_sentence_bleu": mean_bleu}

    return compute_metrics


def export_checkpoint(source: Path, destination: Path) -> None:
    export_nllb_weights_dir(source, destination)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune NLLB for RU↔AB")
    parser.add_argument("--model", default=DEFAULT_NLLB_MODEL)
    parser.add_argument("--train", type=Path, default=TRAIN_PARALLEL_PATH)
    parser.add_argument("--dev", type=Path, default=DEV_HOLDOUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_FINETUNED_DIR)
    parser.add_argument("--epochs", type=int, default=TRAIN_NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=TRAIN_PER_DEVICE_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint folder to resume training",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-dev-samples", type=int, default=500)
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Disable dev eval (faster smoke runs on CPU)",
    )
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--export-weights",
        action="store_true",
        help="After training, copy checkpoint to ./weights",
    )
    args = parser.parse_args()

    if not args.train.is_file():
        print(f"ERROR: {args.train} missing. Run prepare_parallel.py", file=sys.stderr)
        return 1

    import torch
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    train_pairs = load_train_pairs(args.train, args.max_train_samples)
    dev_pairs = (
        []
        if args.skip_eval or args.max_dev_samples == 0
        else load_dev_pairs(args.dev, args.max_dev_samples) if args.dev.is_file() else []
    )
    print(f"Train pairs: {len(train_pairs)}, dev pairs: {len(dev_pairs)}")

    model_path, inferred_local = resolve_train_model(args.model)
    local_only = args.local_only or inferred_local
    if local_only:
        print(f"Loading model from local path: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        local_files_only=local_only,
    )

    if resolve_lang_token_id(tokenizer, TGT_LANG_CODE) is None:
        info = extend_for_abkhazian(tokenizer, model)
        print(f"Extended tokenizer for Abkhazian: {info}")

    train_rows = build_training_rows(train_pairs[:32] if args.dry_run else train_pairs)
    dev_rows = build_training_rows(dev_pairs[:16] if args.dry_run else dev_pairs)

    tokenized_train = tokenize_dataset(train_rows, tokenizer)
    tokenized_dev = tokenize_dataset(dev_rows, tokenizer) if dev_rows else None

    if args.dry_run:
        print(f"Dry run OK — train rows: {len(tokenized_train)}, dev rows: {len(tokenized_dev or [])}")
        return 0

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    use_cuda = torch.cuda.is_available()
    learning_rate = args.learning_rate if args.learning_rate is not None else TRAIN_LEARNING_RATE

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output),
        eval_strategy="steps" if tokenized_dev is not None else "no",
        eval_steps=TRAIN_EVAL_STEPS,
        save_steps=TRAIN_EVAL_STEPS,
        logging_steps=TRAIN_LOGGING_STEPS,
        learning_rate=learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=TRAIN_GRADIENT_ACCUMULATION_STEPS,
        weight_decay=TRAIN_WEIGHT_DECAY,
        warmup_ratio=TRAIN_WARMUP_RATIO,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        generation_max_length=TRAIN_MAX_TARGET_LENGTH,
        fp16=TRAIN_FP16 and use_cuda,
        label_smoothing_factor=TRAIN_LABEL_SMOOTHING if TRAIN_LABEL_SMOOTHING > 0 else 0.0,
        save_total_limit=TRAIN_SAVE_TOTAL_LIMIT,
        load_best_model_at_end=tokenized_dev is not None,
        metric_for_best_model="mean_sentence_bleu",
        greater_is_better=True,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_dev,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(tokenizer) if tokenized_dev is not None else None,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    training_args_bin = args.output / "training_args.bin"
    if training_args_bin.is_file():
        training_args_bin.unlink()
    print(f"Saved fine-tuned model to {args.output}")

    if args.export_weights:
        destination = _ROOT / "weights"
        export_checkpoint(args.output, destination)
        print(f"Exported contest weights to {destination}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
