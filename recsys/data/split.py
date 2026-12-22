"""Temporal train/val/test split with strict no-future-leakage guards.

Guards (see ``assert_no_leakage``):
  1. Temporal boundary: max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)
  2. No identical (user_id, video_id, timestamp) event spans ANY pair of splits
     (train ∩ val, val ∩ test, or train ∩ test).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from recsys.config import TRAIN_FRACTION, VAL_FRACTION


@dataclass(frozen=True)
class TemporalSplit:
    """Immutable container for the three chronologically ordered splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def boundaries(self) -> tuple[float, float]:
        return float(self.train["timestamp"].max()), float(self.val["timestamp"].max())


def temporal_split(
    df: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
) -> TemporalSplit:
    """Split an interaction log into train/val/test by global timestamp."""
    if not df["timestamp"].is_monotonic_increasing:
        df = df.sort_values("timestamp").reset_index(drop=True)

    train_end_ts = df["timestamp"].quantile(train_fraction)
    val_end_ts = df["timestamp"].quantile(train_fraction + val_fraction)

    train = df[df["timestamp"] <= train_end_ts]
    val = df[(df["timestamp"] > train_end_ts) & (df["timestamp"] <= val_end_ts)]
    test = df[df["timestamp"] > val_end_ts]

    split = TemporalSplit(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
    assert_no_leakage(split)
    return split


def _event_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [frame["user_id"].to_numpy(), frame["video_id"].to_numpy(), frame["timestamp"].to_numpy()]
    )


def assert_no_leakage(split: TemporalSplit) -> None:
    """Raise AssertionError if any temporal ordering or overlap guard fails."""
    train, val, test = split.train, split.val, split.test
    if len(train) == 0 or len(test) == 0:
        raise AssertionError("train and test splits must be non-empty")

    # Guard 1: strict temporal ordering across splits.
    train_max = train["timestamp"].max()
    if len(val):
        val_min, val_max = val["timestamp"].min(), val["timestamp"].max()
        assert train_max <= val_min, f"LEAKAGE: train max ts {train_max} > val min ts {val_min}"
        assert val_max <= test["timestamp"].min(), (
            f"LEAKAGE: val max ts {val_max} > test min ts {test['timestamp'].min()}"
        )
    else:
        assert train_max <= test["timestamp"].min(), (
            f"LEAKAGE: train max ts {train_max} > test min ts {test['timestamp'].min()}"
        )

    # Guard 2: disjoint (user_id, video_id, timestamp) keys across ALL split pairs.
    train_idx = _event_keys(train)
    test_idx = _event_keys(test)
    if len(train_idx.intersection(test_idx)) > 0:
        raise AssertionError(
            f"LEAKAGE: {len(train_idx.intersection(test_idx))} identical events in train and test"
        )
    if len(val):
        val_idx = _event_keys(val)
        if len(train_idx.intersection(val_idx)) > 0:
            raise AssertionError(
                f"LEAKAGE: {len(train_idx.intersection(val_idx))} identical events in train and val"
            )
        if len(val_idx.intersection(test_idx)) > 0:
            raise AssertionError(
                f"LEAKAGE: {len(val_idx.intersection(test_idx))} identical events in val and test"
            )


def split_stats(split: TemporalSplit) -> dict:
    """Coverage and sparsity diagnostics for a temporal split."""
    train, val, test = split.train, split.val, split.test
    train_users = set(train["user_id"].unique())
    train_items = set(train["video_id"].unique())
    test_users = set(test["user_id"].unique())
    test_items = set(test["video_id"].unique())

    n_users = len(train_users | test_users | set(val["user_id"].unique()))
    n_items = len(train_items | test_items | set(val["video_id"].unique()))
    total = len(train) + len(val) + len(test)
    density = total / (n_users * n_items) if n_users and n_items else 0.0

    return {
        "n_interactions_total": int(total),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "n_users": int(n_users),
        "n_items": int(n_items),
        "matrix_density": round(density, 6),
        "train_positive_rate": round(float(train["engaged"].mean()), 4),
        "test_positive_rate": round(float(test["engaged"].mean()), 4),
        "warm_test_users": int(len(test_users & train_users)),
        "cold_test_users": int(len(test_users - train_users)),
        "cold_test_items": int(len(test_items - train_items)),
        "train_end_ts": float(train["timestamp"].max()),
        "test_start_ts": float(test["timestamp"].min()),
    }
