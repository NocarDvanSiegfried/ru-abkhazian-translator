"""Contest NLLB translator with batched RU→AB inference."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch

from src.nllb_config import (
    INFERENCE_MAX_NEW_TOKENS,
    INFERENCE_NUM_BEAMS,
    SRC_LANG_CODE,
    TGT_LANG_CODE,
)
from src.nllb_inference import (
    forced_bos_id,
    load_nllb_from_weights,
)
from src.nllb_inference_utils import (
    batch_items_by_source_length,
    compute_max_new_tokens,
    estimate_source_token_count,
    max_source_length_for_batch,
)
from src.postprocess import clean_translation, normalize_abkhaz_whitespace


@dataclass
class TranslationResult:
    rid: int
    translation: str
    elapsed_sec: float


class NllbTranslator:
    def __init__(
        self,
        weights_dir: Path,
        *,
        batch_size: int = 8,
        num_beams: int = INFERENCE_NUM_BEAMS,
        max_new_tokens: int | None = None,
        dynamic_batching: bool = True,
    ) -> None:
        if not weights_dir.is_dir():
            raise FileNotFoundError(f"Weights directory not found: {weights_dir}")
        self._batch_size = max(1, batch_size)
        self._num_beams = num_beams
        self._max_new_tokens_cap = max_new_tokens or INFERENCE_MAX_NEW_TOKENS
        self._dynamic_batching = dynamic_batching
        self._model, self._tokenizer, self._device = load_nllb_from_weights(weights_dir)
        self._forced_bos = forced_bos_id(self._tokenizer, TGT_LANG_CODE)

    def _translate_texts(self, texts: list[str]) -> list[str]:
        if not texts:
            return []

        self._tokenizer.src_lang = SRC_LANG_CODE
        if hasattr(self._tokenizer, "set_src_lang_special_tokens"):
            self._tokenizer.set_src_lang_special_tokens(SRC_LANG_CODE)

        source_lengths = [estimate_source_token_count(text) for text in texts]
        max_new_tokens = min(
            self._max_new_tokens_cap,
            compute_max_new_tokens(max(source_lengths)),
        )
        max_source_length = max_source_length_for_batch(texts)

        inputs = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_source_length,
        )
        inputs = {key: value.to(self._device) for key, value in inputs.items()}

        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                forced_bos_token_id=self._forced_bos,
                num_beams=self._num_beams,
                max_new_tokens=max_new_tokens,
            )

        decoded = self._tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return [
            normalize_abkhaz_whitespace(clean_translation(text))
            for text in decoded
        ]

    def translate_batch(self, items: list[dict]) -> list[TranslationResult]:
        batches = (
            batch_items_by_source_length(items, self._batch_size)
            if self._dynamic_batching
            else [
                items[offset : offset + self._batch_size]
                for offset in range(0, len(items), self._batch_size)
            ]
        )

        results_by_rid: dict[int, TranslationResult] = {}
        for batch in batches:
            started = time.perf_counter()
            translations = self._translate_texts([item["src"] for item in batch])
            elapsed = time.perf_counter() - started
            per_item = elapsed / max(len(batch), 1)
            for item, translation in zip(batch, translations, strict=True):
                results_by_rid[item["rid"]] = TranslationResult(
                    rid=item["rid"],
                    translation=translation,
                    elapsed_sec=per_item,
                )
            if self._device.type == "cuda":
                torch.cuda.empty_cache()

        return [results_by_rid[item["rid"]] for item in items]


def log_model_info(weights_dir: Path, device: torch.device) -> None:
    print("Backend: nllb")
    print(f"Weights directory: {weights_dir.resolve()}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Inference device: {device}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
