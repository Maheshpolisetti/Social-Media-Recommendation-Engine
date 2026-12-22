"""Integration tests for FastAPI serving and end-to-end 3-stage pipeline."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys.artifacts import save_pipeline
from recsys.config import set_seeds
from recsys.data.split import temporal_split
from recsys.data.vocab import build_vocab
from recsys.eval.run_eval import evaluate_full_pipeline
from recsys.ranking.ranker import train_ranker
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.collab_social import CollabSocialRetriever
from recsys.retrieval.train import compute_item_embeddings, compute_user_embeddings, train_two_tower
from recsys.serving import app as app_module
from recsys.serving.service import RecommenderService
from tests.fixtures import unit_test_interactions_and_graph


@pytest.fixture(scope="module")
def mini_env(tmp_path_factory):
    set_seeds(42)
    df, follows = unit_test_interactions_and_graph(num_users=60, num_items=180, seed=5)
    split = temporal_split(df)
    train = split.train
    vocab = build_vocab(train, df)

    tt = train_two_tower(train[train["engaged"] == 1], vocab, epochs=4, batch_size=64, seed=42)
    warm_ids = np.array(sorted(vocab.item2idx.keys()), dtype=np.int64)
    item_emb = compute_item_embeddings(tt.model, vocab, warm_ids)
    content_index = ItemANNIndex(item_emb, warm_ids)

    warm_users = np.array(sorted(vocab.user2idx.keys()), dtype=np.int64)
    user_embs = compute_user_embeddings(tt.model, vocab, warm_users)
    user_emb_map = {int(u): user_embs[i] for i, u in enumerate(warm_users)}

    collab = CollabSocialRetriever.fit(train, vocab, follows=follows, seed=42)
    rr = train_ranker(
        train, split.val, user_emb_map, content_index, collab, vocab, max_positives=2000, seed=42
    )

    out_dir = tmp_path_factory.mktemp("artifacts")
    save_pipeline(
        out_dir,
        tt.model,
        vocab,
        rr.priors,
        rr.booster,
        item_emb,
        warm_ids,
        collab,
        {"dataset": "unit_test_fixture"},
    )
    service = RecommenderService.from_artifacts(out_dir)
    return {
        "service": service,
        "known_user": int(warm_users[0]),
        "train": train,
        "test": split.test,
        "vocab": vocab,
        "user_emb_map": user_emb_map,
        "content_index": content_index,
        "collab": collab,
        "booster": rr.booster,
        "priors": rr.priors,
    }


def test_service_and_mmr_scores_consistent(mini_env):
    service = mini_env["service"]
    user = mini_env["known_user"]
    res = service.recommend_with_metrics(user, k=10, use_mmr=True)
    assert len(res.recommendations) == 10
    assert [r.rank for r in res.recommendations] == list(range(1, 11))
    assert len({r.video_id for r in res.recommendations}) == 10
    assert all(0.0 <= r.norm_score <= 1.0 for r in res.recommendations)
    assert all(r.source in {"content", "collaborative", "both"} for r in res.recommendations)

    # Disabling MMR guarantees strictly non-increasing raw LightGBM scores.
    raw_res = service.recommend_with_metrics(user, k=10, use_mmr=False)
    scores = [r.score for r in raw_res.recommendations]
    assert scores == sorted(scores, reverse=True)


def test_service_allows_k_above_100(mini_env):
    service = mini_env["service"]
    user = mini_env["known_user"]
    recs = service.recommend(user, k=120, use_mmr=True)
    assert len(recs) == 120


def test_fastapi_endpoints(mini_env):
    service = mini_env["service"]
    user = mini_env["known_user"]
    with TestClient(app_module.app) as client:
        app_module._state["service"] = service
        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["model_loaded"] is True

        resp = client.get(f"/recommend?user={user}&k=5&use_mmr=true")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 5
        assert body["known_user"] is True
        assert "diversity" in body
        assert "pre_mmr_ils" in body["diversity"]
        assert "post_mmr_ils" in body["diversity"]

        assert client.get("/recommend?user=1&k=0").status_code == 422


def test_eval_harness_produces_all_metrics(mini_env):
    metrics = evaluate_full_pipeline(
        train=mini_env["train"],
        test=mini_env["test"],
        vocab=mini_env["vocab"],
        user_emb_map=mini_env["user_emb_map"],
        content_index=mini_env["content_index"],
        collab_retriever=mini_env["collab"],
        booster=mini_env["booster"],
        priors=mini_env["priors"],
    )
    assert "recall@10" in metrics["retrieval"]
    assert "recall@200" in metrics["retrieval"]
    assert "roc_auc" in metrics["ranking"]
    assert "lgbm_ndcg@10" in metrics["ranking"]
    assert "pre_mmr_ils" in metrics["diversity"]
    assert "post_mmr_ils" in metrics["diversity"]
    assert "ils_reduction_pct" in metrics["diversity"]
