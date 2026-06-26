"""Parallel corpus parsing, cleaning, and dev split for RU→AB."""

from __future__ import annotations

import csv
import json
import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# Abkhaz-specific Cyrillic letters (zadanie.md).
ABKHAZ_LETTER_RE = re.compile(r"[ӷӡқҟԥҭҳҵҷҽҿҩџьәҕҧ]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
REPLACEMENT_CHAR = "\ufffd"

QUOTE_NORMALIZE = str.maketrans(
    {
        "\u00ab": '"',
        "\u00bb": '"',
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
    }
)

RELIGIOUS_PATTERNS = (
    re.compile(r"\bбибли", re.IGNORECASE),
    re.compile(r"\bиисус", re.IGNORECASE),
    re.compile(r"\bиегов", re.IGNORECASE),
    re.compile(r"\bбог\b", re.IGNORECASE),
    re.compile(r"\bгоспод", re.IGNORECASE),
    re.compile(r"\bапостол", re.IGNORECASE),
    re.compile(r"\bцарств", re.IGNORECASE),
    re.compile(r"\bмолитв", re.IGNORECASE),
    re.compile(r"\bсатан", re.IGNORECASE),
    re.compile(r"\bпетр\s+\d", re.IGNORECASE),
    re.compile(r"\bлук[аи]\s+\d", re.IGNORECASE),
    re.compile(r"\bбыт(?:ие)?\b", re.IGNORECASE),
)

DEFAULT_DEV_SIZE = 3000
LENGTH_BUCKETS = (
    (0, 50, "short"),
    (51, 80, "medium"),
    (81, 150, "long"),
    (151, 10_000, "very_long"),
)


@dataclass(frozen=True)
class ParallelPair:
    ru: str
    ab: str


@dataclass
class PrepareStats:
    raw_rows: int = 0
    parsed_rows: int = 0
    valid_rows: int = 0
    deduped_rows: int = 0
    rejected: Counter[str] = field(default_factory=Counter)


def normalize_text(text: str) -> str:
    cleaned = text.translate(QUOTE_NORMALIZE).strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def length_bucket(char_len: int) -> str:
    for low, high, name in LENGTH_BUCKETS:
        if low <= char_len <= high:
            return name
    return "very_long"


def cyrillic_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for char in letters if CYRILLIC_RE.match(char)) / len(letters)


def has_abkhaz_markers(text: str) -> bool:
    return ABKHAZ_LETTER_RE.search(text) is not None


def is_religious_text(text: str) -> bool:
    return any(pattern.search(text) for pattern in RELIGIOUS_PATTERNS)


def is_valid_pair(pair: ParallelPair) -> tuple[bool, str]:
    if not pair.ru or not pair.ab:
        return False, "empty_ru_or_ab"
    if REPLACEMENT_CHAR in pair.ru or REPLACEMENT_CHAR in pair.ab:
        return False, "corrupted_unicode"
    if cyrillic_ratio(pair.ru) < 0.3:
        return False, "ru_not_cyrillic"
    if cyrillic_ratio(pair.ab) < 0.3:
        return False, "ab_not_cyrillic"
    if not has_abkhaz_markers(pair.ab):
        return False, "ab_missing_abkhaz_letters"
    if pair.ru.strip() == pair.ab.strip():
        return False, "ru_equals_ab"
    return True, "ok"


def parse_csv_rows(path: Path) -> Iterator[ParallelPair]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {path}")
        fields = {name.strip().lower() for name in reader.fieldnames}
        if "ru" not in fields or "ab" not in fields:
            raise ValueError(f"Expected ru,ab columns, got {reader.fieldnames}")
        for row in reader:
            ru = normalize_text(row.get("ru", "") or "")
            ab = normalize_text(row.get("ab", "") or "")
            if ru or ab:
                yield ParallelPair(ru=ru, ab=ab)


def filter_valid_pairs(
    pairs: list[ParallelPair],
    stats: PrepareStats | None = None,
) -> list[ParallelPair]:
    valid: list[ParallelPair] = []
    for pair in pairs:
        ok, reason = is_valid_pair(pair)
        if ok:
            valid.append(pair)
        elif stats is not None:
            stats.rejected[reason] += 1
    return valid


def filter_length_outliers(
    pairs: list[ParallelPair],
    *,
    min_ratio: float = 0.15,
    max_ratio: float = 4.0,
    stats: PrepareStats | None = None,
) -> list[ParallelPair]:
    """Drop pairs with extreme RU/AB length mismatch (day 6 — train quality)."""
    kept: list[ParallelPair] = []
    for pair in pairs:
        ru_len = max(len(pair.ru), 1)
        ab_len = max(len(pair.ab), 1)
        ratio = ab_len / ru_len
        if min_ratio <= ratio <= max_ratio:
            kept.append(pair)
        elif stats is not None:
            stats.rejected["length_ratio_outlier"] += 1
    return kept


def dedupe_pairs(pairs: list[ParallelPair]) -> list[ParallelPair]:
    seen: set[str] = set()
    unique: list[ParallelPair] = []
    for pair in pairs:
        key = pair.ru.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(pair)
    return unique


def stratified_dev_split(
    pairs: list[ParallelPair],
    *,
    dev_size: int,
    seed: int,
) -> tuple[list[ParallelPair], list[ParallelPair]]:
    if dev_size <= 0:
        return pairs, []
    if dev_size >= len(pairs):
        raise ValueError("dev_size must be smaller than corpus size")

    rng = random.Random(seed)
    buckets: dict[str, list[ParallelPair]] = {}
    for pair in pairs:
        buckets.setdefault(length_bucket(len(pair.ru)), []).append(pair)

    dev: list[ParallelPair] = []
    train: list[ParallelPair] = []
    total = len(pairs)
    bucket_names = sorted(buckets.keys())

    targets: dict[str, int] = {}
    allocated = 0
    for index, bucket_name in enumerate(bucket_names):
        bucket_len = len(buckets[bucket_name])
        if index == len(bucket_names) - 1:
            targets[bucket_name] = dev_size - allocated
        else:
            share = round(dev_size * bucket_len / total)
            share = max(1, min(share, bucket_len - 1, dev_size - allocated - 1))
            targets[bucket_name] = share
            allocated += share

    for bucket_name in bucket_names:
        bucket_pairs = buckets[bucket_name]
        rng.shuffle(bucket_pairs)
        take = min(targets[bucket_name], len(bucket_pairs))
        dev.extend(bucket_pairs[:take])
        train.extend(bucket_pairs[take:])

    if len(dev) > dev_size:
        rng.shuffle(dev)
        overflow = dev[dev_size:]
        dev = dev[:dev_size]
        train.extend(overflow)
    elif len(dev) < dev_size:
        rng.shuffle(train)
        need = dev_size - len(dev)
        dev.extend(train[:need])
        train = train[need:]

    rng.shuffle(dev)
    rng.shuffle(train)
    return train, dev


def pairs_to_eval_json(pairs: list[ParallelPair], *, start_rid: int = 0) -> list[dict[str, Any]]:
    return [
        {"rid": start_rid + index, "src": pair.ru, "translation": pair.ab}
        for index, pair in enumerate(pairs)
    ]


def copy_baseline_hypothesis(reference_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy Russian source as hypothesis (~5.2 BLEU per contest note)."""
    return [
        {"rid": item["rid"], "translation": item["src"]}
        for item in reference_items
    ]


def analyze_corpus(pairs: list[ParallelPair]) -> dict[str, Any]:
    ru_lengths = [len(pair.ru) for pair in pairs]
    ab_lengths = [len(pair.ab) for pair in pairs]
    bucket_counts = Counter(length_bucket(length) for length in ru_lengths)
    religious = sum(1 for pair in pairs if is_religious_text(pair.ru))

    return {
        "count": len(pairs),
        "ru_length": {
            "mean": round(statistics.mean(ru_lengths), 1) if ru_lengths else 0,
            "median": round(statistics.median(ru_lengths), 1) if ru_lengths else 0,
            "p90": round(sorted(ru_lengths)[int(0.9 * len(ru_lengths)) - 1], 1)
            if ru_lengths
            else 0,
            "max": max(ru_lengths) if ru_lengths else 0,
        },
        "ab_length": {
            "mean": round(statistics.mean(ab_lengths), 1) if ab_lengths else 0,
            "median": round(statistics.median(ab_lengths), 1) if ab_lengths else 0,
        },
        "length_buckets": dict(sorted(bucket_counts.items())),
        "religious_fraction": round(religious / len(pairs), 4) if pairs else 0.0,
        "abkhaz_marker_fraction": round(
            sum(1 for pair in pairs if has_abkhaz_markers(pair.ab)) / len(pairs),
            4,
        )
        if pairs
        else 0.0,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, pairs: list[ParallelPair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps({"ru": pair.ru, "ab": pair.ab}, ensure_ascii=False))
            file.write("\n")


def prepare_parallel_corpus(
    csv_path: Path,
    *,
    dev_size: int = DEFAULT_DEV_SIZE,
    seed: int = 42,
) -> tuple[list[ParallelPair], list[ParallelPair], PrepareStats, dict[str, Any]]:
    stats = PrepareStats()
    parsed = list(parse_csv_rows(csv_path))
    stats.raw_rows = stats.parsed_rows = len(parsed)

    valid = filter_valid_pairs(parsed, stats)
    stats.valid_rows = len(valid)
    filtered = filter_length_outliers(valid, stats=stats)
    deduped = dedupe_pairs(filtered)
    stats.deduped_rows = len(deduped)

    train, dev = stratified_dev_split(deduped, dev_size=dev_size, seed=seed)
    corpus_stats = {
        "source": str(csv_path),
        "prepare": {
            "raw_rows": stats.raw_rows,
            "valid_rows": stats.valid_rows,
            "deduped_rows": stats.deduped_rows,
            "train_rows": len(train),
            "dev_rows": len(dev),
            "rejected": dict(stats.rejected),
        },
        "train": analyze_corpus(train),
        "dev": analyze_corpus(dev),
    }
    return train, dev, stats, corpus_stats
