"""NLLB contest inference helpers: length bucketing and token budgets."""

from __future__ import annotations

from src.nllb_config import (
    INFERENCE_MAX_NEW_TOKENS,
    INFERENCE_MAX_NEW_TOKENS_BASE,
    INFERENCE_MAX_NEW_TOKENS_MIN,
    INFERENCE_MAX_SOURCE_LENGTH,
    INFERENCE_NEW_TOKENS_PER_SRC_TOKEN,
)


def estimate_source_token_count(text: str) -> int:
    """Rough token estimate for contest-length Russian sentences (~4 chars/token)."""
    stripped = text.strip()
    if not stripped:
        return 1
    return max(1, len(stripped) // 4 + 1)


def compute_max_new_tokens(
    source_token_count: int,
    *,
    base: int = INFERENCE_MAX_NEW_TOKENS_BASE,
    multiplier: int = INFERENCE_NEW_TOKENS_PER_SRC_TOKEN,
    minimum: int = INFERENCE_MAX_NEW_TOKENS_MIN,
    cap: int = INFERENCE_MAX_NEW_TOKENS,
) -> int:
    """Lezgin/Chechen NLLB heuristic: base + multiplier * src_len, capped."""
    budget = base + multiplier * max(source_token_count, 1)
    return max(minimum, min(cap, budget))


def batch_items_by_source_length(items: list[dict], batch_size: int) -> list[list[dict]]:
    """Sort by source length and chunk — reduces padding waste in batched generate."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not items:
        return []

    ordered = sorted(items, key=lambda item: len(str(item.get("src", ""))))
    batches: list[list[dict]] = []
    for offset in range(0, len(ordered), batch_size):
        batches.append(ordered[offset : offset + batch_size])
    return batches


def max_source_length_for_batch(texts: list[str]) -> int:
    """Encoder truncation budget for a batch (never exceeds global cap)."""
    if not texts:
        return INFERENCE_MAX_SOURCE_LENGTH
    longest = max(estimate_source_token_count(text) for text in texts)
    return min(INFERENCE_MAX_SOURCE_LENGTH, max(32, longest + 8))
