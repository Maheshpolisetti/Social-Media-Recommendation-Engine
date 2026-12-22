"""Stage-2 LightGBM feature builder over dual-channel candidates and train priors.

All priors are fit strictly on the TRAIN split (no future leakage). ``watch_ratio``
is clipped to ``WATCH_RATIO_CLIP_MAX`` to prevent extreme loop outliers from
distorting mean engagement features.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.config import WATCH_RATIO_CLIP_MAX
from recsys.data.vocab import Vocab
from recsys.retrieval.collab_social import CollabSocialRetriever


@dataclass(frozen=True)
class RankerPriors:
    """Train-only item, user, author, and category engagement priors."""

    item_pop_log: dict[int, float]
    item_mean_watch: dict[int, float]
    user_activity_log: dict[int, float]
    user_mean_watch: dict[int, float]
    user_cat_counts: dict[tuple[int, int], float]
    item_duration_bucket: dict[int, int]
    item_category_idx: dict[int, int]
    global_mean_watch: float

    @classmethod
    def from_train(cls, train: pd.DataFrame, vocab: Vocab) -> "RankerPriors":
        clipped = train["watch_ratio"].clip(lower=0.0, upper=WATCH_RATIO_CLIP_MAX)
        work = train[["user_id", "video_id", "category"]].copy()
        work["watch_clipped"] = clipped

        item_counts = work.groupby("video_id").size()
        item_watch = work.groupby("video_id")["watch_clipped"].mean()
        user_counts = work.groupby("user_id").size()
        user_watch = work.groupby("user_id")["watch_clipped"].mean()
        uc_counts = work.groupby(["user_id", "category"]).size()

        return cls(
            item_pop_log={int(k): float(np.log1p(v)) for k, v in item_counts.items()},
            item_mean_watch={int(k): float(v) for k, v in item_watch.items()},
            user_activity_log={int(k): float(np.log1p(v)) for k, v in user_counts.items()},
            user_mean_watch={int(k): float(v) for k, v in user_watch.items()},
            user_cat_counts={
                (int(u), int(c)): float(np.log1p(v)) for (u, c), v in uc_counts.items()
            },
            item_duration_bucket=dict(vocab.item_duration_bucket),
            item_category_idx=dict(vocab.item_category_idx),
            global_mean_watch=float(clipped.mean()) if len(clipped) else 0.0,
        )


FEATURE_NAMES: list[str] = [
    "content_score",
    "collab_score",
    "in_both_channels",
    "item_pop_log",
    "item_mean_watch",
    "user_activity_log",
    "user_mean_watch",
    "category_affinity_log",
    "item_duration_bucket",
    "follows_author",
    "is_2hop_follow",
]


def feature_names() -> list[str]:
    return list(FEATURE_NAMES)


def build_features(
    user_ids: np.ndarray,
    video_ids: np.ndarray,
    content_scores: np.ndarray,
    collab_scores: np.ndarray,
    in_both_flags: np.ndarray,
    priors: RankerPriors,
    collab_retriever: CollabSocialRetriever | None = None,
) -> np.ndarray:
    """Assemble vectorized (n_pairs, len(FEATURE_NAMES)) float32 feature matrix."""
    n = len(user_ids)
    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)

    out[:, 0] = np.asarray(content_scores, dtype=np.float32)
    out[:, 1] = np.asarray(collab_scores, dtype=np.float32)
    out[:, 2] = np.asarray(in_both_flags, dtype=np.float32)

    g_watch = priors.global_mean_watch
    for i in range(n):
        u = int(user_ids[i])
        v = int(video_ids[i])
        cat = priors.item_category_idx.get(v, 0)
        out[i, 3] = priors.item_pop_log.get(v, 0.0)
        out[i, 4] = priors.item_mean_watch.get(v, g_watch)
        out[i, 5] = priors.user_activity_log.get(u, 0.0)
        out[i, 6] = priors.user_mean_watch.get(u, g_watch)
        out[i, 7] = priors.user_cat_counts.get((u, cat), 0.0)
        out[i, 8] = float(priors.item_duration_bucket.get(v, 1))
        if collab_retriever is not None:
            f1, f2 = collab_retriever.relationship_flags(u, v)
            out[i, 9] = f1
            out[i, 10] = f2
    return out
