"""Tests for Dual-Channel (200+200) retrieval, seen filtering, and MMR diversity."""
from __future__ import annotations

import numpy as np
import pytest

from recsys.data.split import temporal_split
from recsys.data.vocab import build_vocab
from recsys.reranking.mmr import (
    category_coverage_at_k,
    intra_list_similarity,
    minmax_normalize,
    mmr_rerank,
)
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.collab_social import CollabSocialRetriever
from recsys.retrieval.dual_channel import DualChannelRetriever
from tests.fixtures import unit_test_interactions_and_graph


def test_dual_channel_merges_and_filters_seen():
    df, follows = unit_test_interactions_and_graph(num_users=40, num_items=260, seed=10)
    split = temporal_split(df)
    vocab = build_vocab(split.train, df)

    item_ids = np.array(sorted(vocab.item2idx.keys()), dtype=np.int64)
    rng = np.random.default_rng(10)
    item_emb = rng.normal(size=(len(item_ids), 16)).astype("float32")
    content_index = ItemANNIndex(item_emb, item_ids)
    collab = CollabSocialRetriever.fit(split.train, vocab, follows=follows, seed=10)
    dual = DualChannelRetriever(content_index, collab, content_pool_size=200, collab_pool_size=200)

    user_id = int(next(iter(vocab.user2idx.keys())))
    seen = set(split.train.loc[split.train["user_id"] == user_id, "video_id"].astype(int).tolist())
    user_vec = rng.normal(size=(16,)).astype("float32")
    cands = dual.retrieve(user_id, user_vec, exclude_ids=seen)

    assert len(cands) > 0
    cand_ids = [c.video_id for c in cands]
    assert len(cand_ids) == len(set(cand_ids))  # deduplicated
    assert seen.isdisjoint(set(cand_ids))       # seen items excluded
    assert all(c.source in {"content", "collaborative", "both"} for c in cands)
    assert any(c.source == "both" for c in cands)


def test_minmax_normalize_bounds():
    normed = minmax_normalize(np.array([0.2, 0.5, 0.8]))
    assert normed[0] == pytest.approx(0.0)
    assert normed[1] == pytest.approx(0.5)
    assert normed[2] == pytest.approx(1.0)
    const = minmax_normalize(np.array([0.4, 0.4]))
    assert np.all(const == 1.0)


def test_mmr_reduces_ils_and_improves_category_coverage():
    # Build 20 items: top-10 by relevance are identical clones in category 1;
    # items 11..20 span distinct orthogonal directions in categories 2..11.
    dim = 12
    item_ids = np.arange(1, 21, dtype=np.int64)
    emb = np.zeros((20, dim), dtype=np.float32)
    cat_map: dict[int, int] = {}

    for i in range(10):
        emb[i, 0] = 1.0
        cat_map[int(item_ids[i])] = 1
    for i in range(10, 20):
        emb[i, (i - 10) + 1] = 1.0
        cat_map[int(item_ids[i])] = (i - 10) + 2

    index = ItemANNIndex(emb, item_ids)
    candidates = [
        {"video_id": int(item_ids[i]), "score": 0.99 - i * 0.01, "source": "content"}
        for i in range(20)
    ]

    pre_top10 = [c["video_id"] for c in candidates[:10]]
    mmr_out = mmr_rerank(candidates, index, top_k=10, pool_size=20, lambda_param=0.65)
    post_top10 = [m.video_id for m in mmr_out]

    pre_ils = intra_list_similarity(pre_top10, index)
    post_ils = intra_list_similarity(post_top10, index)
    pre_cov = category_coverage_at_k(pre_top10, cat_map, k=10)
    post_cov = category_coverage_at_k(post_top10, cat_map, k=10)

    assert pre_ils == pytest.approx(1.0)
    assert post_ils < pre_ils
    assert post_cov > pre_cov
    assert [m.rank for m in mmr_out] == list(range(1, 11))
