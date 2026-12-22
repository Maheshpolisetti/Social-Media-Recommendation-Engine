"""Offline evaluation metrics: Recall@K, HitRate@K, DCG@K, NDCG@K."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def recall_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(set(retrieved[:k]) & relevant_set) / len(relevant_set)


def hit_rate_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return 1.0 if set(retrieved[:k]) & relevant_set else 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    rels = np.asarray(relevances[:k], dtype=float)
    if rels.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rels.size + 2))
    return float(np.sum(rels / discounts))


def ndcg_at_k(ranked_relevances: Sequence[float], k: int) -> float:
    dcg = dcg_at_k(ranked_relevances, k)
    ideal = dcg_at_k(sorted(ranked_relevances, reverse=True), k)
    if ideal == 0.0:
        return 0.0
    return dcg / ideal


def mean_recall_at_k(
    per_user_retrieved: dict[int, Sequence[int]],
    per_user_relevant: dict[int, set[int]],
    k: int,
) -> float:
    scores = [
        recall_at_k(per_user_retrieved.get(u, []), rel, k)
        for u, rel in per_user_relevant.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def mean_hit_rate_at_k(
    per_user_retrieved: dict[int, Sequence[int]],
    per_user_relevant: dict[int, set[int]],
    k: int,
) -> float:
    scores = [
        hit_rate_at_k(per_user_retrieved.get(u, []), rel, k)
        for u, rel in per_user_relevant.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0
