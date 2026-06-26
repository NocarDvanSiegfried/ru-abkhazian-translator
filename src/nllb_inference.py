"""NLLB inference helpers for probe and contest-oriented export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.nllb_config import PROBE_MAX_LENGTH, PROBE_NUM_BEAMS, SRC_LANG_CODE, TGT_LANG_CODE
from src.nllb_extend import extend_for_abkhazian
from src.nllb_lang import resolve_lang_token_id


def load_nllb_from_weights(
    weights_dir: Path | str,
    *,
    device: torch.device | None = None,
) -> tuple[Any, Any, torch.device]:
    """Load fine-tuned or base NLLB checkpoint from local weights directory."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    resolved = Path(weights_dir)
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if resolved_device.type == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if resolved_device.type == "cuda" else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        resolved,
        local_files_only=True,
        dtype=dtype,
    )
    model.to(resolved_device)
    model.eval()

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    if resolve_lang_token_id(tokenizer, TGT_LANG_CODE) is None:
        extend_for_abkhazian(tokenizer, model)

    return model, tokenizer, resolved_device


def load_nllb_model_and_tokenizer(
    model_name: str,
    *,
    device: torch.device | None = None,
    extend_abkhazian: bool = True,
    local_files_only: bool = False,
) -> tuple[Any, Any, torch.device, dict[str, Any]]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )
    dtype = torch.float16 if resolved_device.type == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    model.to(resolved_device)
    model.eval()

    extension_info: dict[str, Any] = {}
    if extend_abkhazian and resolve_lang_token_id(tokenizer, TGT_LANG_CODE) is None:
        extension_info = extend_for_abkhazian(tokenizer, model)

    return model, tokenizer, resolved_device, extension_info


def forced_bos_id(tokenizer: Any, lang_code: str) -> int:
    token_id = resolve_lang_token_id(tokenizer, lang_code)
    if token_id is None:
        raise ValueError(f"Language code not in tokenizer: {lang_code}")
    return token_id


def translate_ru_to_ab(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    device: torch.device,
    num_beams: int = PROBE_NUM_BEAMS,
    max_length: int = PROBE_MAX_LENGTH,
) -> str:
    tokenizer.src_lang = SRC_LANG_CODE
    tokenizer.tgt_lang = TGT_LANG_CODE
    if hasattr(tokenizer, "set_src_lang_special_tokens"):
        tokenizer.set_src_lang_special_tokens(SRC_LANG_CODE)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    bos_id = forced_bos_id(tokenizer, TGT_LANG_CODE)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            forced_bos_token_id=bos_id,
            num_beams=num_beams,
            max_new_tokens=max_length,
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def translate_batch_ru_to_ab(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    device: torch.device,
    num_beams: int = PROBE_NUM_BEAMS,
    max_length: int = PROBE_MAX_LENGTH,
) -> list[str]:
    if not texts:
        return []

    tokenizer.src_lang = SRC_LANG_CODE
    if hasattr(tokenizer, "set_src_lang_special_tokens"):
        tokenizer.set_src_lang_special_tokens(SRC_LANG_CODE)

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    bos_id = forced_bos_id(tokenizer, TGT_LANG_CODE)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            forced_bos_token_id=bos_id,
            num_beams=num_beams,
            max_new_tokens=max_length,
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)
