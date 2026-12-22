"""Stage-1 Dual-Channel Candidate Generation (200 Content ANN + 200 Collab/Social).

Merges and deduplicates candidates from:
  1. Content-Based ANN Channel (Top-200 cosine similarity via ItemANNIndex)
  2. Collaborative / Follow-to-Followers Channel (Top-200 ALS + 1/2-hop graph)

Every merged candidate records its provenance (``content``, ``collaborative``,
or ``both``) and preserves both channel scores for downstream Stage-2 ranking.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recsys.config import COLLAB_POOL_SIZE, CONTENT_POOL_SIZE
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.collab_social import CollabSocialRetriever


@dataclass(frozen=True)
class Candidate:
    video_id: int
    content_score: float
    collab_score: float
    source: str  # "content" | "collaborative" | "both"

    @property
    def fused_stage1_score(self) -> float:
        return self.content_score + self.collab_score


class DualChannelRetriever:
    """Orchestrates Top-200 Content ANN + Top-200 Collaborative/Social retrieval."""

    def __init__(
        self,
        content_index: ItemANNIndex,
        collab_retriever: CollabSocialRetriever,
        content_pool_size: int = CONTENT_POOL_SIZE,
        collab_pool_size: int = COLLAB_POOL_SIZE,
    ):
        self.content_index = content_index
        self.collab_retriever = collab_retriever
        self.content_pool_size = int(content_pool_size)
        self.collab_pool_size = int(collab_pool_size)

    def retrieve(
        self,
        user_id: int,
        user_embedding: np.ndarray,
        exclude_ids: set[int] | None = None,
    ) -> list[Candidate]:
        """Return deduplicated merged candidates with channel attribution."""
        seen = exclude_ids or set()
        exclude_list = [seen] if seen else None

        # Channel 1: Content-Based ANN (Top-200)
        q = np.asarray(user_embedding, dtype=np.float32).reshape(1, -1)
        content_res = self.content_index.search(
            q, k=self.content_pool_size, exclude_ids=exclude_list
        )
        content_map: dict[int, float] = {}
        for vid, score in zip(content_res.indices[0], content_res.scores[0]):
            if score > -1e8:
                content_map[int(vid)] = float(score)

        # Channel 2: Collaborative / Follow-to-Followers (Top-200)
        collab_pairs = self.collab_retriever.retrieve(
            int(user_id), k=self.collab_pool_size, exclude_ids=seen
        )
        collab_map: dict[int, float] = {int(vid): float(score) for vid, score in collab_pairs}

        # Union & deduplicate preserving source channel metadata
        all_ids = set(content_map.keys()) | set(collab_map.keys())
        merged: list[Candidate] = []
        for vid in all_ids:
            in_content = vid in content_map
            in_collab = vid in collab_map
            if in_content and in_collab:
                source = "both"
            elif in_content:
                source = "content"
            else:
                source = "collaborative"
            merged.append(
                Candidate(
                    video_id=vid,
                    content_score=content_map.get(vid, 0.0),
                    collab_score=collab_map.get(vid, 0.0),
                    source=source,
                )
            )
        merged.sort(key=lambda c: c.fused_stage1_score, reverse=True)
        return merged
