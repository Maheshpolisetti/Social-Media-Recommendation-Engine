"""In-process 3-stage Social Media Recommendation Service.

Stage 1: Dual-Channel Retrieval (Top-200 Content ANN + Top-200 Collab/Social)
Stage 2: LightGBM Ranker (batched scoring over merged candidates)
Stage 3: Maximal Marginal Relevance (MMR) Diversity Re-Ranking (Top-50 -> Top-K)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recsys.artifacts import LoadedPipeline, load_pipeline
from recsys.config import (
    ARTIFACT_DIR,
    COLLAB_POOL_SIZE,
    CONTENT_POOL_SIZE,
    DEFAULT_RECOMMEND_K,
    MMR_CANDIDATE_POOL,
    MMR_LAMBDA,
)
from recsys.ranking.ranker import score_batch
from recsys.reranking.mmr import category_coverage_at_k, intra_list_similarity, mmr_rerank
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.dual_channel import DualChannelRetriever
from recsys.retrieval.train import compute_user_embeddings


@dataclass(frozen=True)
class Recommendation:
    video_id: int
    score: float         # MMR score (matches served rank order)
    ranker_score: float  # Raw LightGBM P(engage)
    norm_score: float    # Min-max normalized LightGBM score in [0, 1]
    content_score: float
    collab_score: float
    source: str          # "content" | "collaborative" | "both"
    rank: int


@dataclass(frozen=True)
class RecommendResponse:
    recommendations: list[Recommendation]
    pre_mmr_ils: float
    post_mmr_ils: float
    category_coverage_at_10: int
    candidate_pool_size: int


class RecommenderService:
    """Three-stage Social Media Recommender backed by persisted artifacts."""

    def __init__(
        self,
        pipeline: LoadedPipeline,
        content_pool_size: int = CONTENT_POOL_SIZE,
        collab_pool_size: int = COLLAB_POOL_SIZE,
        mmr_pool_size: int = MMR_CANDIDATE_POOL,
        mmr_lambda: float = MMR_LAMBDA,
    ):
        self._p = pipeline
        self._index = ItemANNIndex(pipeline.item_embeddings, pipeline.item_ids)
        self._dual = DualChannelRetriever(
            content_index=self._index,
            collab_retriever=pipeline.collab_retriever,
            content_pool_size=content_pool_size,
            collab_pool_size=collab_pool_size,
        )
        self._mmr_pool_size = int(mmr_pool_size)
        self._mmr_lambda = float(mmr_lambda)

    @classmethod
    def from_artifacts(cls, directory: Path = ARTIFACT_DIR) -> "RecommenderService":
        return cls(load_pipeline(directory))

    @property
    def meta(self) -> dict:
        return dict(self._p.meta)

    @property
    def ann_backend(self) -> str:
        return self._index.backend

    def is_known_user(self, user_id: int) -> bool:
        return int(user_id) in self._p.vocab.user2idx

    def recommend_with_metrics(
        self,
        user_id: int,
        k: int = DEFAULT_RECOMMEND_K,
        exclude_ids: set[int] | None = None,
        use_mmr: bool = True,
    ) -> RecommendResponse:
        if k <= 0:
            raise ValueError("k must be positive")
        uid = int(user_id)

        user_vec = compute_user_embeddings(self._p.model, self._p.vocab, np.array([uid]))[0]
        cands = self._dual.retrieve(uid, user_vec, exclude_ids=exclude_ids)
        if not cands:
            return RecommendResponse([], 0.0, 0.0, 0, 0)

        c_ids = np.array([c.video_id for c in cands], dtype=np.int64)
        c_scores = np.array([c.content_score for c in cands], dtype=np.float32)
        cf_scores = np.array([c.collab_score for c in cands], dtype=np.float32)
        both_flags = np.array([1.0 if c.source == "both" else 0.0 for c in cands], dtype=np.float32)

        ranker_scores = score_batch(
            self._p.booster,
            np.full(len(c_ids), uid, dtype=np.int64),
            c_ids,
            c_scores,
            cf_scores,
            both_flags,
            self._p.priors,
            self._p.collab_retriever,
        )

        cand_dicts = [
            {
                "video_id": int(c.video_id),
                "score": float(ranker_scores[i]),
                "source": c.source,
                "content_score": float(c.content_score),
                "collab_score": float(c.collab_score),
            }
            for i, c in enumerate(cands)
        ]
        pre_sorted = sorted(cand_dicts, key=lambda d: d["score"], reverse=True)
        pre_ids = [d["video_id"] for d in pre_sorted[:k]]
        pre_ils = intra_list_similarity(pre_ids, self._index)

        if use_mmr:
            pool_eff = max(self._mmr_pool_size, k)
            mmr_items = mmr_rerank(
                cand_dicts,
                self._index,
                top_k=k,
                pool_size=pool_eff,
                lambda_param=self._mmr_lambda,
            )
            recs = [
                Recommendation(
                    video_id=m.video_id,
                    score=m.mmr_score,
                    ranker_score=m.ranker_score,
                    norm_score=m.norm_score,
                    content_score=m.content_score,
                    collab_score=m.collab_score,
                    source=m.source,
                    rank=m.rank,
                )
                for m in mmr_items
            ]
        else:
            top_slice = pre_sorted[:k]
            recs = [
                Recommendation(
                    video_id=d["video_id"],
                    score=d["score"],
                    ranker_score=d["score"],
                    norm_score=d["score"],
                    content_score=d["content_score"],
                    collab_score=d["collab_score"],
                    source=d["source"],
                    rank=r + 1,
                )
                for r, d in enumerate(top_slice)
            ]

        post_ids = [r.video_id for r in recs]
        post_ils = intra_list_similarity(post_ids, self._index)
        cov = category_coverage_at_k(post_ids, self._p.vocab.item_category_idx, k=min(10, k))
        return RecommendResponse(
            recommendations=recs,
            pre_mmr_ils=pre_ils,
            post_mmr_ils=post_ils,
            category_coverage_at_10=cov,
            candidate_pool_size=len(cands),
        )

    def recommend(
        self,
        user_id: int,
        k: int = DEFAULT_RECOMMEND_K,
        exclude_ids: set[int] | None = None,
        use_mmr: bool = True,
    ) -> list[Recommendation]:
        return self.recommend_with_metrics(
            user_id=user_id, k=k, exclude_ids=exclude_ids, use_mmr=use_mmr
        ).recommendations
