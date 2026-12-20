"""Retrieval metrics for span-based question answering."""

from __future__ import annotations

import re

_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def contains_gold(chunk_text: str, gold_spans: list[str]) -> bool:
    """A chunk is relevant if it contains any annotated answer span."""
    chunk = normalize(chunk_text)
    return any(normalize(span) in chunk for span in gold_spans if span.strip())


def recall_at_k(rankings: list[list[str]], golds: list[list[str]], k: int) -> float:
    """Fraction of questions with a relevant chunk in the top k."""
    hits = 0
    for chunks, gold in zip(rankings, golds):
        if any(contains_gold(c, gold) for c in chunks[:k]):
            hits += 1
    return hits / len(rankings) if rankings else 0.0


def reciprocal_rank(chunks: list[str], gold: list[str]) -> float:
    for rank, chunk in enumerate(chunks, start=1):
        if contains_gold(chunk, gold):
            return 1.0 / rank
    return 0.0


def mrr(rankings: list[list[str]], golds: list[list[str]]) -> float:
    scores = [reciprocal_rank(c, g) for c, g in zip(rankings, golds)]
    return sum(scores) / len(scores) if scores else 0.0
