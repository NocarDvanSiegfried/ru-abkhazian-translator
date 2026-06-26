"""Extend NLLB tokenizer/model with abk_Cyrl (not in original FLORES-200 set)."""

from __future__ import annotations

from typing import Any

from src.nllb_config import ABK_SEED_LANG_CODE, TGT_LANG_CODE
from src.nllb_lang import lang_code_to_token, resolve_lang_token_id


def add_language_token(
    tokenizer: Any,
    lang_code: str,
) -> int:
    """Register a new FLORES-style language code on the tokenizer."""
    token = lang_code_to_token(lang_code)
    existing = resolve_lang_token_id(tokenizer, lang_code)
    if existing is not None:
        return existing

    added = tokenizer.add_tokens([token], special_tokens=True)
    if added < 1:
        return resolve_lang_token_id(tokenizer, lang_code) or tokenizer.unk_token_id

    token_id = resolve_lang_token_id(tokenizer, lang_code)
    if token_id is None:
        raise RuntimeError(f"Failed to add language token {lang_code}")

    lang_map = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(lang_map, dict):
        lang_map[lang_code] = token_id

    return token_id


def seed_language_embedding(
    model: Any,
    tokenizer: Any,
    lang_code: str,
    *,
    seed_lang_code: str = ABK_SEED_LANG_CODE,
) -> None:
    """Initialize new language token embedding from an existing language code."""
    import torch  # noqa: PLC0415 — optional until train/inference runs

    target_id = resolve_lang_token_id(tokenizer, lang_code)
    seed_id = resolve_lang_token_id(tokenizer, seed_lang_code)
    if target_id is None or seed_id is None:
        raise ValueError(f"Cannot seed {lang_code} from {seed_lang_code}")

    embeddings = model.get_input_embeddings().weight.data
    embeddings[target_id] = embeddings[seed_id].clone()


def extend_for_abkhazian(
    tokenizer: Any,
    model: Any,
    *,
    seed_lang_code: str = ABK_SEED_LANG_CODE,
) -> dict[str, int]:
    """Add abk_Cyrl and resize model embeddings."""
    old_vocab = len(tokenizer)
    abk_id = add_language_token(tokenizer, TGT_LANG_CODE)
    if len(tokenizer) > old_vocab:
        model.resize_token_embeddings(len(tokenizer))
    seed_language_embedding(model, tokenizer, TGT_LANG_CODE, seed_lang_code=seed_lang_code)

    if hasattr(model, "config") and getattr(model.config, "vocab_size", None) != len(tokenizer):
        model.config.vocab_size = len(tokenizer)

    return {
        "abk_token_id": abk_id,
        "seed_lang_code": seed_lang_code,
        "vocab_size": len(tokenizer),
    }
