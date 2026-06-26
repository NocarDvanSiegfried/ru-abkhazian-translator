"""When to run second-pass refinement (contest time budget)."""

from __future__ import annotations


def should_refine_source(
    src: str,
    *,
    refine_enabled: bool,
    min_chars: int,
) -> bool:
    if not refine_enabled:
        return False
    if min_chars <= 0:
        return True
    return len(src) >= min_chars
