"""Unit tests for ranking and retrieval metrics."""
from __future__ import annotations

import math

import pytest

from recsys.eval.metrics import dcg_at_k, hit_rate_at_k, ndcg_at_k, recall_at_k


def test_recall_at_k():
    assert recall_at_k([10, 20, 30, 40], {20, 30, 60, 70}, k=3) == pytest.approx(0.5)
    assert recall_at_k([1, 2, 3], {8, 9}, k=3) == 0.0
    assert recall_at_k([1, 2, 3], set(), k=3) == 0.0


def test_hit_rate_at_k():
    assert hit_rate_at_k([1, 2, 3], {3}, k=3) == 1.0
    assert hit_rate_at_k([1, 2, 3], {3}, k=2) == 0.0


def test_dcg_and_ndcg():
    assert dcg_at_k([1, 0, 1], k=3) == pytest.approx(1.0 + 1.0 / math.log2(4))
    assert ndcg_at_k([1, 1, 0, 0], k=4) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0, 1, 1], k=4) < 1.0
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0
