from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from src.config import (
    CUDA_EMPTY_CACHE_BETWEEN_ITEMS,
    ENABLE_REFINE,
    GENERATION_DO_SAMPLE,
    GENERATION_TEMPERATURE,
    GENERATION_TOP_K,
    GENERATION_TOP_P,
    MODEL_ID,
)
from src.postprocess import clean_translation
from src.prompts import build_translation_messages
from src.token_budget import estimate_max_new_tokens


@dataclass
class TranslationResult:
    rid: int
    translation: str
    elapsed_sec: float
    refined: bool


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def assert_no_meta_tensors(model: torch.nn.Module) -> None:
    meta_names = [
        name for name, param in model.named_parameters() if param.device.type == "meta"
    ]
    if meta_names:
        preview = ", ".join(meta_names[:5])
        suffix = "..." if len(meta_names) > 5 else ""
        raise RuntimeError(f"Model parameters on meta device: {preview}{suffix}")


def log_model_device(model: torch.nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    param_devices = {param.device.type for param in model.parameters()}
    print(f"Inference device: {device}")
    print(f"Model dtype: {dtype}")
    print(f"Parameter devices: {sorted(param_devices)}")
    assert_no_meta_tensors(model)


class GemmaTranslator:
    def __init__(self, weights_dir: Path) -> None:
        if not weights_dir.exists():
            raise FileNotFoundError(
                f"Weights directory not found: {weights_dir}. "
                "Run `python download_weights.py` first."
            )
        self._device = resolve_device()
        self._dtype = resolve_dtype(self._device)

        self._processor = AutoProcessor.from_pretrained(
            weights_dir,
            local_files_only=True,
        )
        self._model = self._load_model(weights_dir)
        self._model.eval()
        log_model_device(self._model, self._device, self._dtype)

    def _load_model(self, weights_dir: Path) -> AutoModelForCausalLM:
        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            model = AutoModelForCausalLM.from_pretrained(
                weights_dir,
                local_files_only=True,
                dtype="auto",
                device_map="auto",
            )
            self._device = next(model.parameters()).device
            return model

        return AutoModelForCausalLM.from_pretrained(
            weights_dir,
            local_files_only=True,
            dtype=self._dtype,
            low_cpu_mem_usage=True,
        ).to(self._device)

    def _decode_response(self, output_ids: torch.Tensor, input_len: int) -> str:
        response = self._processor.decode(
            output_ids[0][input_len:],
            skip_special_tokens=False,
        )
        parse_response = getattr(self._processor, "parse_response", None)
        if callable(parse_response):
            parsed = parse_response(response)
            if isinstance(parsed, dict):
                return str(parsed.get("content") or parsed.get("text") or response)
            if isinstance(parsed, str):
                return parsed
        return self._processor.decode(
            output_ids[0][input_len:],
            skip_special_tokens=True,
        )

    def _generate_from_messages(
        self,
        messages: list[dict[str, str]],
        token_budget: int,
    ) -> str:
        text = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._processor(text=text, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        input_len = inputs["input_ids"].shape[-1]

        generate_kwargs: dict = {
            "max_new_tokens": token_budget,
            "do_sample": GENERATION_DO_SAMPLE,
        }
        if GENERATION_DO_SAMPLE:
            generate_kwargs.update(
                {
                    "temperature": GENERATION_TEMPERATURE,
                    "top_p": GENERATION_TOP_P,
                    "top_k": GENERATION_TOP_K,
                }
            )

        with torch.inference_mode():
            outputs = self._model.generate(**inputs, **generate_kwargs)

        raw = self._decode_response(outputs, input_len)
        return clean_translation(raw)

    def translate(
        self,
        src: str,
        max_new_tokens: int | None = None,
    ) -> str:
        return self._generate_from_messages(
            build_translation_messages(src),
            estimate_max_new_tokens(src, max_new_tokens),
        )

    def translate_batch(
        self,
        items: list[dict],
        max_new_tokens: int | None = None,
        *,
        refine: bool | None = None,
        refine_min_chars: int | None = None,
    ) -> list[TranslationResult]:
        results: list[TranslationResult] = []
        for item in items:
            started = time.perf_counter()
            translation = self.translate(item["src"], max_new_tokens=max_new_tokens)
            elapsed_sec = time.perf_counter() - started
            results.append(
                TranslationResult(
                    rid=item["rid"],
                    translation=translation,
                    elapsed_sec=elapsed_sec,
                    refined=False,
                )
            )
            if self._device.type == "cuda" and CUDA_EMPTY_CACHE_BETWEEN_ITEMS:
                torch.cuda.empty_cache()
        return results


def log_model_info(weights_dir: Path) -> None:
    print(f"Model id (reference): {MODEL_ID}")
    print(f"Weights directory: {weights_dir.resolve()}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Refine pass default: {ENABLE_REFINE}")
