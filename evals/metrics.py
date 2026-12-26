"""Pure evaluation metrics for retrieval and answer quality.

All functions are dependency-free and deterministic, so the eval suite and its
unit tests run offline with no API key.
"""
from __future__ import annotations

from collections.abc import Sequence


def recall_at_k(expected: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of expected sources found within the top-``k`` retrieved."""
    expected_set = set(expected)
    if not expected_set:
        return 0.0
    top = set(retrieved[:k])
    return len(expected_set & top) / len(expected_set)


def precision_at_k(expected: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of the top-``k`` retrieved that are expected (relevant)."""
    if k <= 0:
        return 0.0
    expected_set = set(expected)
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if r in expected_set)
    return hits / len(top)


def reciprocal_rank(expected: Sequence[str], retrieved: Sequence[str]) -> float:
    """1/rank of the first relevant result (0 if none). Averaged => MRR."""
    expected_set = set(expected)
    for rank, source in enumerate(retrieved, start=1):
        if source in expected_set:
            return 1.0 / rank
    return 0.0


def keyword_faithfulness(answer: str, expected_keywords: Sequence[str]) -> float:
    """Fraction of expected keywords present in the answer (case-insensitive)."""
    if not expected_keywords:
        return 0.0
    low = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return hits / len(expected_keywords)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
