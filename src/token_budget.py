"""Token budget helpers (no torch — safe for unit tests)."""

from __future__ import annotations

from src.config import MAX_NEW_TOKENS_CAP, MIN_NEW_TOKENS, REFINE_MAX_NEW_TOKENS_RATIO, TOKENS_PER_SOURCE_WORD


def estimate_max_new_tokens(src: str, override: int | None = None) -> int:
    if override is not None:
        return override
    word_count = len(src.split())
    estimated = int(word_count * TOKENS_PER_SOURCE_WORD)
    return min(MAX_NEW_TOKENS_CAP, max(MIN_NEW_TOKENS, estimated))


def estimate_refine_max_new_tokens(src: str, draft: str, override: int | None = None) -> int:
    base = estimate_max_new_tokens(src, override)
    draft_words = len(draft.split())
    draft_budget = int(draft_words * REFINE_MAX_NEW_TOKENS_RATIO)
    return min(MAX_NEW_TOKENS_CAP, max(base, draft_budget, MIN_NEW_TOKENS))
