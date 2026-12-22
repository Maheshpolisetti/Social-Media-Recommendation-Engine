"""Train-only ID and content vocabularies.

Any user or item appearing only in validation/test maps to UNKNOWN_ID (0),
forcing cold-start items through the content-feature path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.config import DURATION_BUCKETS, UNKNOWN_ID


def _fit_id_map(values: np.ndarray) -> dict[int, int]:
    uniques = np.sort(np.unique(values))
    return {int(v): i + 1 for i, v in enumerate(uniques)}


def _duration_bucket(duration_ms: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bucketize durations into 1..DURATION_BUCKETS-1 (0 reserved for UNKNOWN)."""
    # len(edges) == DURATION_BUCKETS - 2 -> np.digitize returns 0..DURATION_BUCKETS-2
    # Shift by +1 so every bucket 1..DURATION_BUCKETS-1 is reachable and used.
    idx = np.digitize(duration_ms, edges) + 1
    return np.clip(idx, 1, DURATION_BUCKETS - 1).astype(np.int64)


@dataclass(frozen=True)
class Vocab:
    user2idx: dict[int, int]
    item2idx: dict[int, int]
    category2idx: dict[int, int]
    duration_edges: np.ndarray
    item_category_idx: dict[int, int]
    item_duration_bucket: dict[int, int]
    item_author_id: dict[int, int]

    @property
    def num_users(self) -> int:
        return len(self.user2idx) + 1

    @property
    def num_items(self) -> int:
        return len(self.item2idx) + 1

    @property
    def num_categories(self) -> int:
        return len(self.category2idx) + 1

    @property
    def num_duration_buckets(self) -> int:
        return DURATION_BUCKETS

    def map_users(self, ids: np.ndarray) -> np.ndarray:
        return np.array([self.user2idx.get(int(v), UNKNOWN_ID) for v in ids], dtype=np.int64)

    def map_items(self, ids: np.ndarray) -> np.ndarray:
        return np.array([self.item2idx.get(int(v), UNKNOWN_ID) for v in ids], dtype=np.int64)

    def item_content(self, video_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cats = np.array(
            [self.item_category_idx.get(int(v), UNKNOWN_ID) for v in video_ids],
            dtype=np.int64,
        )
        durs = np.array(
            [self.item_duration_bucket.get(int(v), 1) for v in video_ids],
            dtype=np.int64,
        )
        return cats, durs


def build_vocab(train: pd.DataFrame, catalog: pd.DataFrame | None = None) -> Vocab:
    """Fit ID maps and duration quantile edges strictly on ``train``.

    ``catalog`` (optional) provides static item content attributes (category,
    duration, author_id) for cold items unseen in train.
    """
    user2idx = _fit_id_map(train["user_id"].to_numpy())
    item2idx = _fit_id_map(train["video_id"].to_numpy())

    train_categories = np.sort(train["category"].unique())
    category2idx = {int(c): i + 1 for i, c in enumerate(train_categories) if int(c) != UNKNOWN_ID}

    quantiles = np.linspace(0, 1, DURATION_BUCKETS)[1:-1]
    duration_edges = np.quantile(train["video_duration_ms"].to_numpy(), quantiles)

    meta_source = catalog if catalog is not None else train
    agg_dict: dict[str, tuple[str, str]] = {
        "category": ("category", "first"),
        "duration": ("video_duration_ms", "median"),
    }
    if "author_id" in meta_source.columns:
        agg_dict["author_id"] = ("author_id", "first")

    item_meta = meta_source.groupby("video_id").agg(**agg_dict).reset_index()
    item_category_idx = {
        int(row.video_id): category2idx.get(int(row.category), UNKNOWN_ID)
        for row in item_meta.itertuples()
    }
    dur_buckets = _duration_bucket(item_meta["duration"].to_numpy(), duration_edges)
    item_duration_bucket = {
        int(v): int(b) for v, b in zip(item_meta["video_id"].to_numpy(), dur_buckets)
    }
    if "author_id" in item_meta.columns:
        item_author_id = {
            int(row.video_id): int(row.author_id) for row in item_meta.itertuples()
        }
    else:
        item_author_id = {}

    return Vocab(
        user2idx=user2idx,
        item2idx=item2idx,
        category2idx=category2idx,
        duration_edges=duration_edges,
        item_category_idx=item_category_idx,
        item_duration_bucket=item_duration_bucket,
        item_author_id=item_author_id,
    )
