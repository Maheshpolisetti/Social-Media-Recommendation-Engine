"""Leakage prevention and vocabulary tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.config import DURATION_BUCKETS
from recsys.data.split import TemporalSplit, assert_no_leakage, split_stats, temporal_split
from recsys.data.vocab import _duration_bucket, build_vocab
from tests.fixtures import unit_test_interactions_and_graph


def test_temporal_boundary_holds():
    df, _ = unit_test_interactions_and_graph(seed=1)
    split = temporal_split(df)
    assert split.train["timestamp"].max() <= split.val["timestamp"].min()
    assert split.val["timestamp"].max() <= split.test["timestamp"].min()
    assert split.train["timestamp"].max() <= split.test["timestamp"].min()


def test_assert_no_leakage_raises_on_future_row_in_train():
    cols = ["user_id", "video_id", "timestamp", "watch_ratio", "engaged"]
    train = pd.DataFrame([[1, 1, 100.0, 3.0, 1], [2, 2, 999.0, 3.0, 1]], columns=cols)
    test = pd.DataFrame([[3, 3, 500.0, 3.0, 1]], columns=cols)
    leaky = TemporalSplit(train=train, val=train.iloc[0:0], test=test)
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_no_leakage(leaky)


def test_assert_no_leakage_raises_on_train_val_overlap():
    cols = ["user_id", "video_id", "timestamp", "watch_ratio", "engaged"]
    shared = [7, 7, 100.0, 3.0, 1]
    train = pd.DataFrame([[1, 1, 50.0, 3.0, 1], shared], columns=cols)
    val = pd.DataFrame([shared, [2, 2, 150.0, 3.0, 1]], columns=cols)
    test = pd.DataFrame([[3, 3, 200.0, 3.0, 1]], columns=cols)
    leaky = TemporalSplit(train=train, val=val, test=test)
    with pytest.raises(AssertionError, match="train and val"):
        assert_no_leakage(leaky)


def test_assert_no_leakage_raises_on_val_test_overlap():
    cols = ["user_id", "video_id", "timestamp", "watch_ratio", "engaged"]
    shared = [9, 9, 200.0, 3.0, 1]
    train = pd.DataFrame([[1, 1, 50.0, 3.0, 1]], columns=cols)
    val = pd.DataFrame([[2, 2, 150.0, 3.0, 1], shared], columns=cols)
    test = pd.DataFrame([shared, [3, 3, 250.0, 3.0, 1]], columns=cols)
    leaky = TemporalSplit(train=train, val=val, test=test)
    with pytest.raises(AssertionError, match="val and test"):
        assert_no_leakage(leaky)


def test_duration_buckets_cover_full_range():
    durations = np.linspace(1000.0, 60000.0, 200)
    quantiles = np.linspace(0, 1, DURATION_BUCKETS)[1:-1]
    edges = np.quantile(durations, quantiles)
    buckets = _duration_bucket(durations, edges)
    assert int(buckets.min()) == 1
    assert int(buckets.max()) == DURATION_BUCKETS - 1


def test_vocab_fit_on_train_excludes_future_only_items():
    df, _ = unit_test_interactions_and_graph(seed=3)
    split = temporal_split(df)
    vocab = build_vocab(split.train, df)
    future_only = set(split.test["video_id"].unique()) - set(split.train["video_id"].unique())
    for item in list(future_only)[:20]:
        assert vocab.item2idx.get(int(item), 0) == 0


def test_split_stats_consistent():
    df, _ = unit_test_interactions_and_graph(seed=4)
    split = temporal_split(df)
    stats = split_stats(split)
    assert stats["n_train"] + stats["n_val"] + stats["n_test"] == stats["n_interactions_total"]
    assert 0.0 <= stats["matrix_density"] <= 1.0
