"""Stage-3 Maximal Marginal Relevance (MMR) Diversity Re-Ranking.

Formula:
    MMR(i) = lambda * norm_score(i) - (1 - lambda) * max_{j in Selected} cosine_sim(v_i, v_j)

Relevance scores from Stage-2 LightGBM are min-max normalized to [0, 1] before
applying greedy MMR over the top candidate pool (e.g., Top-50 -> final Top-10).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from recsys.config import MMR_CANDIDATE_POOL, MMR_LAMBDA
from recsys.retrieval.ann_index import ItemANNIndex


@dataclass(frozen=True)
class MMRItem:
    video_id: int
    ranker_score: float
    norm_score: float
    mmr_score: float
    rank: int
    source: str = "content"
    content_score: float = 0.0
    collab_score: float = 0.0


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize an array of scores to [0, 1]."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    span = hi - lo
    if span <= 1e-12:
        return np.ones_like(arr)
    return (arr - lo) / span


def intra_list_similarity(video_ids: Sequence[int], content_index: ItemANNIndex) -> float:
    """Average pairwise cosine similarity among recommended items (lower = more diverse)."""
    vecs = [content_index.get_vector(int(v)) for v in video_ids]
    vecs = [v for v in vecs if v is not None]
    n = len(vecs)
    if n < 2:
        return 0.0
    mat = np.vstack(vecs).astype(np.float32)
    sim = mat @ mat.T
    tri = sim[np.triu_indices(n, k=1)]
    return float(np.mean(tri)) if tri.size else 0.0


def category_coverage_at_k(
    video_ids: Sequence[int],
    item_category_map: dict[int, int],
    k: int = 10,
) -> int:
    """Count distinct categories/tags represented in the top-k recommendations."""
    cats = {item_category_map.get(int(v), 0) for v in video_ids[:k]}
    cats.discard(0)
    return len(cats)


def mmr_rerank(
    candidates: Sequence[dict],
    content_index: ItemANNIndex,
    top_k: int = 10,
    pool_size: int = MMR_CANDIDATE_POOL,
    lambda_param: float = MMR_LAMBDA,
) -> list[MMRItem]:
    """Apply greedy MMR diversity re-ranking over the top ``pool_size`` items.

    Each entry in ``candidates`` must provide ``video_id`` and ``score``
    (Stage-2 LightGBM relevance score). Optional keys: ``source``,
    ``content_score``, ``collab_score``.
    """
    if top_k <= 0 or not candidates:
        return []

    ordered = sorted(candidates, key=lambda c: float(c["score"]), reverse=True)[:pool_size]
    raw_scores = np.array([float(c["score"]) for c in ordered], dtype=np.float64)
    norm_scores = minmax_normalize(raw_scores)

    vecs = [content_index.get_vector(int(c["video_id"])) for c in ordered]
    unselected = list(range(len(ordered)))
    selected: list[int] = []
    mmr_values: list[float] = []

    # First item is always the highest normalized relevance item.
    first = unselected.pop(0)
    selected.append(first)
    mmr_values.append(float(lambda_param * norm_scores[first]))

    while len(selected) < top_k and unselected:
        best_pos = -1
        best_val = -float("inf")
        for pos, idx in enumerate(unselected):
            v_i = vecs[idx]
            if v_i is None:
                max_sim = 0.0
            else:
                sims = [
                    float(np.dot(v_i, vecs[s_idx])) if vecs[s_idx] is not None else 0.0
                    for s_idx in selected
                ]
                max_sim = max(sims) if sims else 0.0
            mmr_val = lambda_param * float(norm_scores[idx]) - (1.0 - lambda_param) * max_sim
            if mmr_val > best_val:
                best_val = mmr_val
                best_pos = pos
        chosen = unselected.pop(best_pos)
        selected.append(chosen)
        mmr_values.append(best_val)

    return [
        MMRItem(
            video_id=int(ordered[idx]["video_id"]),
            ranker_score=float(ordered[idx]["score"]),
            norm_score=float(norm_scores[idx]),
            mmr_score=float(mmr_values[rank_idx]),
            rank=rank_idx + 1,
            source=str(ordered[idx].get("source", "content")),
            content_score=float(ordered[idx].get("content_score", 0.0)),
            collab_score=float(ordered[idx].get("collab_score", 0.0)),
        )
        for rank_idx, idx in enumerate(selected)
    ]
