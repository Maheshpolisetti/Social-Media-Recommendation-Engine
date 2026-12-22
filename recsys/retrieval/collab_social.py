"""Collaborative filtering + follow-to-followers (social graph) retrieval channel.

Combines:
  1. Implicit ALS latent factors trained strictly on pre-cutoff positive
     interactions (collaborative filtering signal).
  2. 1-hop (direct followees) and 2-hop (follow-of-follow) social graph signals
     for creator-authored posts and friend-engaged items.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recsys.config import (
    ALS_FACTORS,
    ALS_ITERATIONS,
    ALS_REGULARIZATION,
    COLLAB_POOL_SIZE,
    SOCIAL_1HOP_WEIGHT,
    SOCIAL_2HOP_WEIGHT,
)
from recsys.data.vocab import Vocab


@dataclass
class CollabSocialRetriever:
    """Top-N collaborative + social graph candidate retriever."""

    user_item_csr: sp.csr_matrix
    user_factors: np.ndarray
    item_factors: np.ndarray
    idx_to_item_id: np.ndarray
    user_1hop: dict[int, set[int]]
    user_2hop: dict[int, set[int]]
    author_posts: dict[int, list[int]]
    user_engaged_posts: dict[int, list[int]]
    vocab: Vocab
    item_pop_norm: dict[int, float]

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        vocab: Vocab,
        follows: pd.DataFrame | None = None,
        factors: int = ALS_FACTORS,
        regularization: float = ALS_REGULARIZATION,
        iterations: int = ALS_ITERATIONS,
        seed: int = 42,
    ) -> "CollabSocialRetriever":
        """Fit ALS factors and precompute 1-hop / 2-hop social adjacency sets."""
        n_users = vocab.num_users
        n_items = vocab.num_items

        pos = train[train["engaged"] == 1]
        u_idx = vocab.map_users(pos["user_id"].to_numpy())
        i_idx = vocab.map_items(pos["video_id"].to_numpy())
        weights = np.clip(pos["watch_ratio"].to_numpy(dtype=np.float32), 0.1, 10.0)
        valid = (u_idx > 0) & (i_idx > 0)
        u_idx, i_idx, weights = u_idx[valid], i_idx[valid], weights[valid]

        coo = sp.coo_matrix((weights, (u_idx, i_idx)), shape=(n_users, n_items), dtype=np.float32)
        user_item_csr = coo.tocsr()

        # Fit Implicit ALS if available; otherwise fall back to truncated SVD factors.
        try:
            import implicit

            model = implicit.als.AlternatingLeastSquares(
                factors=min(factors, max(2, min(n_users, n_items) - 1)),
                regularization=regularization,
                iterations=iterations,
                random_state=seed,
            )
            model.fit(user_item_csr, show_progress=False)
            user_factors = np.asarray(model.user_factors, dtype=np.float32)
            item_factors = np.asarray(model.item_factors, dtype=np.float32)
        except Exception:
            from scipy.sparse.linalg import svds

            k = min(factors, max(2, min(n_users, n_items) - 2))
            if user_item_csr.nnz > 0 and k >= 2:
                u_s, s_v, vt = svds(user_item_csr.astype(np.float64), k=k)
                sqrt_s = np.sqrt(np.maximum(s_v, 0.0))
                user_factors = (u_s * sqrt_s).astype(np.float32)
                item_factors = (vt.T * sqrt_s).astype(np.float32)
            else:
                user_factors = np.zeros((n_users, factors), dtype=np.float32)
                item_factors = np.zeros((n_items, factors), dtype=np.float32)

        idx_to_item_id = np.zeros(n_items, dtype=np.int64)
        for vid, idx in vocab.item2idx.items():
            idx_to_item_id[idx] = int(vid)

        # Build directed social graph (1-hop followees & 2-hop follow-of-follow).
        user_1hop: dict[int, set[int]] = defaultdict(set)
        if follows is not None and len(follows) > 0:
            for row in follows[["follower_id", "followee_id"]].itertuples(index=False):
                f1, f2 = int(row.follower_id), int(row.followee_id)
                if f1 != f2:
                    user_1hop[f1].add(f2)

        user_2hop: dict[int, set[int]] = {}
        for u, hop1 in user_1hop.items():
            hop2: set[int] = set()
            for friend in hop1:
                hop2.update(user_1hop.get(friend, ()))
            hop2.discard(u)
            hop2 -= hop1
            if hop2:
                user_2hop[u] = hop2

        # Map authors -> active items (sorted by train popularity) and users -> engaged items.
        pop_counts = train.groupby("video_id").size()
        max_pop = float(pop_counts.max()) if len(pop_counts) else 1.0
        item_pop_norm = {int(k): float(v / max_pop) for k, v in pop_counts.items()}

        author_posts: dict[int, list[int]] = defaultdict(list)
        for vid, aid in vocab.item_author_id.items():
            if aid is not None and int(aid) >= 0 and vid in vocab.item2idx:
                author_posts[int(aid)].append(int(vid))
        for aid in author_posts:
            author_posts[aid].sort(key=lambda v: item_pop_norm.get(v, 0.0), reverse=True)

        user_engaged_posts: dict[int, list[int]] = defaultdict(list)
        for row in pos[["user_id", "video_id"]].drop_duplicates().itertuples(index=False):
            vid = int(row.video_id)
            if vid in vocab.item2idx:
                user_engaged_posts[int(row.user_id)].append(vid)
        for uid in user_engaged_posts:
            user_engaged_posts[uid].sort(key=lambda v: item_pop_norm.get(v, 0.0), reverse=True)

        return cls(
            user_item_csr=user_item_csr,
            user_factors=user_factors,
            item_factors=item_factors,
            idx_to_item_id=idx_to_item_id,
            user_1hop=dict(user_1hop),
            user_2hop=user_2hop,
            author_posts=dict(author_posts),
            user_engaged_posts=dict(user_engaged_posts),
            vocab=vocab,
            item_pop_norm=item_pop_norm,
        )

    def social_scores(self, user_id: int, max_per_neighbor: int = 20) -> dict[int, float]:
        """Score items reachable via 1-hop follows and 2-hop follow-of-follows."""
        uid = int(user_id)
        scores: dict[int, float] = defaultdict(float)

        for target, w in (
            *((f, SOCIAL_1HOP_WEIGHT) for f in self.user_1hop.get(uid, ())),
            *((f, SOCIAL_2HOP_WEIGHT) for f in self.user_2hop.get(uid, ())),
        ):
            for vid in self.author_posts.get(target, ())[:max_per_neighbor]:
                scores[vid] += w * (0.5 + 0.5 * self.item_pop_norm.get(vid, 0.0))
            for vid in self.user_engaged_posts.get(target, ())[:max_per_neighbor]:
                scores[vid] += 0.6 * w * (0.5 + 0.5 * self.item_pop_norm.get(vid, 0.0))

        return dict(scores)

    def relationship_flags(self, user_id: int, video_id: int) -> tuple[float, float]:
        """Return (follows_author, is_2hop_follow) binary flags."""
        uid = int(user_id)
        aid = self.vocab.item_author_id.get(int(video_id), -1)
        if aid < 0:
            return 0.0, 0.0
        follows_1 = 1.0 if aid in self.user_1hop.get(uid, ()) else 0.0
        follows_2 = 1.0 if aid in self.user_2hop.get(uid, ()) else 0.0
        return follows_1, follows_2

    def retrieve(
        self,
        user_id: int,
        k: int = COLLAB_POOL_SIZE,
        exclude_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return top-k ``(video_id, collab_social_score)`` pairs for ``user_id``."""
        uid = int(user_id)
        seen = exclude_ids or set()
        merged: dict[int, float] = {}

        # 1. Collaborative filtering scores (ALS / SVD latent dot product).
        u_idx = self.vocab.user2idx.get(uid, 0)
        if u_idx > 0 and u_idx < self.user_factors.shape[0]:
            cf_scores = self.item_factors @ self.user_factors[u_idx]
            cf_scores[0] = -1e9  # exclude UNKNOWN_ID row
            for iid in seen:
                i_idx = self.vocab.item2idx.get(int(iid), 0)
                if i_idx > 0:
                    cf_scores[i_idx] = -1e9
            k_cf = min(k, max(0, len(cf_scores) - 1))
            if k_cf > 0:
                top_rows = np.argpartition(-cf_scores, kth=k_cf - 1)[:k_cf]
                max_abs = float(np.max(np.abs(cf_scores[top_rows]))) if len(top_rows) else 1.0
                scale = max_abs if max_abs > 1e-9 else 1.0
                for row in top_rows:
                    vid = int(self.idx_to_item_id[row])
                    if vid > 0 and vid not in seen:
                        merged[vid] = float(cf_scores[row] / scale)

        # 2. Follow-to-followers social graph boost / expansion.
        soc = self.social_scores(uid)
        if soc:
            max_soc = max(soc.values()) or 1.0
            for vid, s_val in soc.items():
                if vid in seen:
                    continue
                norm_s = float(s_val / max_soc)
                merged[vid] = merged.get(vid, 0.0) + 0.5 * norm_s

        ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:k]
