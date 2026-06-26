"""Post-processing for model output before BLEU evaluation."""

from __future__ import annotations

import re

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
ABKHAZ_SPECIFIC_RE = re.compile(r"[ӷӡқҟԥҭҳҵҷҽҿҩџьәҕҧ]")

THOUGHT_CHANNEL_RE = re.compile(
    r"<\|channel\s*>thought.*?<channel\|>",
    flags=re.DOTALL | re.IGNORECASE,
)
CONTROL_TOKEN_RE = re.compile(r"<\|[^>|]+\|?>|<\|[^>|]+>")
PREAMBLE_RE = re.compile(
    r"^(?:"
    r"Here are (?:a few )?ways.*?"
    r"|This is a .*?"
    r"|Translation:\s*"
    r"|Russian translation:\s*"
    r"|Вот перевод(?: с русского на абхазский)?[:\s]*"
    r"|Перевод(?: на абхазский)?[:\s]*"
    r")",
    flags=re.IGNORECASE | re.DOTALL,
)
MARKDOWN_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
MARKDOWN_HEADER_RE = re.compile(r"^#+\s*", flags=re.MULTILINE)
META_RE = re.compile(
    r"\b(?:Here are|Option \d|Which kind|In summary|This is a|Вот перевод)\b",
    flags=re.IGNORECASE,
)


def cyrillic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    cyrillic_count = sum(1 for char in letters if CYRILLIC_RE.match(char))
    return cyrillic_count / len(letters)


def abkhaz_marker_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for char in letters if ABKHAZ_SPECIFIC_RE.match(char)) / len(letters)


def _extract_translation_block(text: str) -> str:
    for pattern in (
        r'"([^"]{8,})"',
        r"“([^”]{8,})”",
        r'>\s*"([^"]{8,})"',
        r">\s*([^\n]{8,})",
    ):
        matches = re.findall(pattern, text)
        ranked = sorted(
            (match.strip() for match in matches),
            key=lambda value: (abkhaz_marker_ratio(value), cyrillic_ratio(value), len(value)),
            reverse=True,
        )
        if ranked:
            return ranked[0]

    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if lines:
                lines.append("")
            continue
        if cyrillic_ratio(stripped) >= 0.25:
            lines.append(stripped)
        elif lines:
            break

    if lines:
        return "\n".join(lines).strip()
    return text


def clean_translation(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""

    text = THOUGHT_CHANNEL_RE.sub("", text)
    text = re.sub(r"<\|channel\s*>thought.*$", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = CONTROL_TOKEN_RE.sub("", text)
    text = PREAMBLE_RE.sub("", text).strip()
    text = MARKDOWN_BOLD_RE.sub(r"\1", text)
    text = MARKDOWN_HEADER_RE.sub("", text)

    if META_RE.search(text) or abkhaz_marker_ratio(text) < 0.01 and cyrillic_ratio(text) > 0.5:
        extracted = _extract_translation_block(text)
        if abkhaz_marker_ratio(extracted) >= abkhaz_marker_ratio(text) or len(extracted) > len(
            text
        ) * 0.5:
            text = extracted

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_abkhaz_whitespace(text: str) -> str:
    """Collapse stray spaces; keep sentence punctuation and Abkhaz letters intact."""
    if not text:
        return ""
    lines = []
    for line in text.splitlines():
        collapsed = re.sub(r"[ \t]+", " ", line.strip())
        lines.append(collapsed)
    return "\n".join(line for line in lines if line).strip()
