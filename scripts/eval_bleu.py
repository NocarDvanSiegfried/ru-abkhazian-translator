#!/usr/bin/env python3
"""Evaluate hypotheses vs references using sacrebleu (local dev only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sacrebleu.metrics import BLEU


def load_json_list(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list in {path}")
    return payload


def align_by_rid(items: list[dict], field: str) -> dict[int, str]:
    return {item["rid"]: item[field] for item in items}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute sacrebleu on JSON outputs")
    parser.add_argument("--hypothesis", type=Path, required=True, help="output.json")
    parser.add_argument("--reference", type=Path, required=True, help="reference.json")
    parser.add_argument(
        "--report-per-item",
        action="store_true",
        help="Print sentence-level BLEU for each rid",
    )
    args = parser.parse_args()

    hypotheses = load_json_list(args.hypothesis)
    references = load_json_list(args.reference)

    hyp_by_rid = align_by_rid(hypotheses, "translation")
    ref_by_rid = align_by_rid(references, "translation")

    common_rids = sorted(set(hyp_by_rid) & set(ref_by_rid))
    if not common_rids:
        raise ValueError("No overlapping rid values between hypothesis and reference")

    bleu = BLEU(effective_order=True)
    scores: list[float] = []

    for rid in common_rids:
        score = bleu.sentence_score(hyp_by_rid[rid], [ref_by_rid[rid]])
        scores.append(score.score)
        if args.report_per_item:
            print(f"rid={rid}: BLEU={score.score:.2f}")

    corpus = bleu.corpus_score(
        [hyp_by_rid[rid] for rid in common_rids],
        [[ref_by_rid[rid] for rid in common_rids]],
    )
    mean_sentence_bleu = sum(scores) / len(scores)

    print(f"Items evaluated: {len(common_rids)}")
    print(f"Corpus BLEU: {corpus.score:.2f}")
    print(f"Mean sentence BLEU: {mean_sentence_bleu:.2f}")
    print(f"Signature: {bleu.get_signature()}")


if __name__ == "__main__":
    main()
