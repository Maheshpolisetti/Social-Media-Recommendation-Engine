"""Train-only popularity baseline for offline evaluation and cold-start fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd


def popularity_ranking(train: pd.DataFrame, by: str = "engaged") -> np.ndarray:
    """Return train video IDs sorted by descending engagement popularity."""
    if by == "engaged":
        counts = train.groupby("video_id")["engaged"].sum()
        exposure = train.groupby("video_id").size()
        score = counts + exposure / (exposure.max() + 1.0)
    else:
        score = train.groupby("video_id").size()
    return score.sort_values(ascending=False).index.to_numpy()


def popularity_topk(train: pd.DataFrame, k: int) -> np.ndarray:
    return popularity_ranking(train)[:k]
