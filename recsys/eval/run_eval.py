"""Offline evaluation harness for the 3-stage Social Media Recommendation Engine.

Measures:
  * Stage-1 Dual-Channel Retrieval (200 Content ANN + 200 Collab/Social) vs. Popularity
    (Recall@10, Recall@50, Recall@200, HitRate@K)
  * Stage-2 LightGBM Ranker (ROC-AUC on exposed pairs + NDCG@10)
  * Stage-3 MMR Diversity Re-Ranking (Pre-MMR vs. Post-MMR ILS, Diversity Lift %,
    Category/Tag Coverage@10)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from recsys.config import MAX_EVAL_USERS, MMR_CANDIDATE_POOL, MMR_LAMBDA, TOP_K_VALUES
from recsys.data.vocab import Vocab
from recsys.eval.metrics import mean_hit_rate_at_k, mean_recall_at_k, ndcg_at_k
from recsys.eval.popularity import popularity_ranking
from recsys.ranking.features import RankerPriors
from recsys.ranking.ranker import build_training_pairs, score_batch
from recsys.reranking.mmr import category_coverage_at_k, intra_list_similarity, mmr_rerank
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.collab_social import CollabSocialRetriever
from recsys.retrieval.dual_channel import DualChannelRetriever


def _user_relevant(test: pd.DataFrame, allowed_items: set[int]) -> dict[int, set[int]]:
    pos = test[(test["engaged"] == 1) & (test["video_id"].isin(allowed_items))]
    return {int(u): set(g) for u, g in pos.groupby("user_id")["video_id"]}


def _user_seen_map(train: pd.DataFrame) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = defaultdict(set)
    for u, v in zip(train["user_id"].to_numpy(), train["video_id"].to_numpy()):
        seen[int(u)].add(int(v))
    return seen


def _sample_users(users: list[int], seed: int = 42) -> list[int]:
    if len(users) <= MAX_EVAL_USERS:
        return users
    rng = np.random.default_rng(seed)
    return [int(u) for u in rng.choice(users, size=MAX_EVAL_USERS, replace=False)]


def evaluate_full_pipeline(
    train: pd.DataFrame,
    test: pd.DataFrame,
    vocab: Vocab,
    user_emb_map: dict[int, np.ndarray],
    content_index: ItemANNIndex,
    collab_retriever: CollabSocialRetriever,
    booster,
    priors: RankerPriors,
    lambda_param: float = MMR_LAMBDA,
    mmr_pool: int = MMR_CANDIDATE_POOL,
    max_auc_pairs: int = 200_000,
) -> dict:
    """Evaluate Stage-1 retrieval, Stage-2 ranking, and Stage-3 MMR diversity."""
    dual = DualChannelRetriever(content_index, collab_retriever)
    warm_item_set = set(vocab.item2idx.keys())
    seen_map = _user_seen_map(train)

    relevant = _user_relevant(test, warm_item_set)
    eval_users = _sample_users([u for u in relevant if u in vocab.user2idx])
    relevant = {u: relevant[u] for u in eval_users}

    pop_order = popularity_ranking(train).tolist()
    pop_rank_map = {int(v): i for i, v in enumerate(pop_order)}
    max_k = max(TOP_K_VALUES)

    stage1_ret: dict[int, list[int]] = {}
    pop_ret: dict[int, list[int]] = {}
    source_counts = {"content": 0, "collaborative": 0, "both": 0}

    ndcg_ranker_list: list[float] = []
    ndcg_stage1_list: list[float] = []
    ndcg_mmr_list: list[float] = []
    ndcg_pop_list: list[float] = []

    pre_ils_list: list[float] = []
    post_ils_list: list[float] = []
    pre_cov_list: list[int] = []
    post_cov_list: list[int] = []

    for u in eval_users:
        u_vec = user_emb_map.get(u)
        if u_vec is None:
            continue
        cands = dual.retrieve(u, u_vec, exclude_ids=seen_map.get(u))
        if not cands:
            continue

        for c in cands:
            source_counts[c.source] += 1

        c_ids = np.array([c.video_id for c in cands], dtype=np.int64)
        c_scores = np.array([c.content_score for c in cands], dtype=np.float32)
        cf_scores = np.array([c.collab_score for c in cands], dtype=np.float32)
        both_flags = np.array([1.0 if c.source == "both" else 0.0 for c in cands], dtype=np.float32)

        stage1_ret[u] = c_ids.tolist()
        pop_ret[u] = [vid for vid in pop_order if vid not in seen_map.get(u, ())][:max_k]

        lgbm_scores = score_batch(
            booster,
            np.full(len(c_ids), u, dtype=np.int64),
            c_ids,
            c_scores,
            cf_scores,
            both_flags,
            priors,
            collab_retriever,
        )

        cand_dicts = [
            {
                "video_id": int(c.video_id),
                "score": float(lgbm_scores[i]),
                "source": c.source,
                "content_score": float(c.content_score),
                "collab_score": float(c.collab_score),
            }
            for i, c in enumerate(cands)
        ]
        pre_mmr_sorted = sorted(cand_dicts, key=lambda d: d["score"], reverse=True)
        pre_top10 = [d["video_id"] for d in pre_mmr_sorted[:10]]

        mmr_items = mmr_rerank(
            cand_dicts,
            content_index,
            top_k=10,
            pool_size=mmr_pool,
            lambda_param=lambda_param,
        )
        post_top10 = [m.video_id for m in mmr_items]

        rel = relevant[u]
        ndcg_stage1_list.append(ndcg_at_k([1.0 if x in rel else 0.0 for x in c_ids[:10]], 10))
        ndcg_ranker_list.append(ndcg_at_k([1.0 if x in rel else 0.0 for x in pre_top10], 10))
        ndcg_mmr_list.append(ndcg_at_k([1.0 if x in rel else 0.0 for x in post_top10], 10))
        ndcg_pop_list.append(ndcg_at_k([1.0 if x in rel else 0.0 for x in pop_ret[u][:10]], 10))

        pre_ils_list.append(intra_list_similarity(pre_top10, content_index))
        post_ils_list.append(intra_list_similarity(post_top10, content_index))
        pre_cov_list.append(category_coverage_at_k(pre_top10, vocab.item_category_idx, k=10))
        post_cov_list.append(category_coverage_at_k(post_top10, vocab.item_category_idx, k=10))

    # Stage-2 AUC on held-out exposed test pairs (engaged vs. skipped).
    warm_test = test[test["video_id"].isin(warm_item_set) & test["user_id"].isin(vocab.user2idx)]
    x_test, y_test = build_training_pairs(
        warm_test, user_emb_map, content_index, collab_retriever, vocab, priors, max_auc_pairs, seed=7
    )
    if len(np.unique(y_test)) > 1:
        num_iter = booster.best_iteration if booster.best_iteration and booster.best_iteration > 0 else None
        preds = booster.predict(x_test, num_iteration=num_iter)
        roc_auc = float(roc_auc_score(y_test, preds))
    else:
        roc_auc = 0.0

    # Exposed-set NDCG@10 comparing LightGBM ranker vs. popularity baseline.
    exposed_ndcg_ranker, exposed_ndcg_pop = [], []
    per_item = warm_test.groupby(["user_id", "video_id"])["engaged"].max().reset_index()
    for u, grp in per_item.groupby("user_id"):
        rel_arr = grp["engaged"].to_numpy()
        if rel_arr.sum() == 0 or len(grp) < 2:
            continue
        u_int = int(u)
        cand_ids = grp["video_id"].to_numpy(dtype=np.int64)
        u_vec = user_emb_map.get(u_int)
        c_sc = np.array(
            [
                float(np.dot(u_vec, content_index.get_vector(v)))
                if (u_vec is not None and content_index.get_vector(v) is not None)
                else 0.0
                for v in cand_ids
            ],
            dtype=np.float32,
        )
        u_idx = vocab.user2idx.get(u_int, 0)
        cf_sc = np.array(
            [
                float(np.dot(collab_retriever.user_factors[u_idx], collab_retriever.item_factors[vocab.item2idx[v]]))
                if (0 < u_idx < collab_retriever.user_factors.shape[0] and v in vocab.item2idx)
                else 0.0
                for v in cand_ids
            ],
            dtype=np.float32,
        )
        both_fl = ((c_sc > 0.0) & (cf_sc > 0.0)).astype(np.float32)
        sc = score_batch(
            booster, np.full(len(cand_ids), u_int, dtype=np.int64), cand_ids, c_sc, cf_sc, both_fl, priors, collab_retriever
        )
        pop_sc = np.array([-pop_rank_map.get(int(v), 10**9) for v in cand_ids])
        exposed_ndcg_ranker.append(ndcg_at_k(rel_arr[np.argsort(-sc)].tolist(), 10))
        exposed_ndcg_pop.append(ndcg_at_k(rel_arr[np.argsort(-pop_sc)].tolist(), 10))
        if len(exposed_ndcg_ranker) >= MAX_EVAL_USERS:
            break

    mean_pre_ils = float(np.mean(pre_ils_list)) if pre_ils_list else 0.0
    mean_post_ils = float(np.mean(post_ils_list)) if post_ils_list else 0.0
    diversity_lift_pct = (
        ((mean_pre_ils - mean_post_ils) / mean_pre_ils) * 100.0 if mean_pre_ils > 1e-9 else 0.0
    )

    retrieval_metrics: dict = {
        "num_items_indexed": content_index.size,
        "ann_backend": content_index.backend,
        "num_eval_users": len(stage1_ret),
        "candidate_source_counts": source_counts,
    }
    for k in TOP_K_VALUES:
        retrieval_metrics[f"recall@{k}"] = round(mean_recall_at_k(stage1_ret, relevant, k), 4)
        retrieval_metrics[f"hit_rate@{k}"] = round(mean_hit_rate_at_k(stage1_ret, relevant, k), 4)
        retrieval_metrics[f"popularity_recall@{k}"] = round(mean_recall_at_k(pop_ret, relevant, k), 4)

    return {
        "retrieval": retrieval_metrics,
        "ranking": {
            "roc_auc": round(roc_auc, 4),
            "num_auc_pairs": int(len(y_test)),
            "stage1_ndcg@10": round(float(np.mean(ndcg_stage1_list)), 4) if ndcg_stage1_list else 0.0,
            "lgbm_ndcg@10": round(float(np.mean(ndcg_ranker_list)), 4) if ndcg_ranker_list else 0.0,
            "mmr_ndcg@10": round(float(np.mean(ndcg_mmr_list)), 4) if ndcg_mmr_list else 0.0,
            "popularity_ndcg@10": round(float(np.mean(ndcg_pop_list)), 4) if ndcg_pop_list else 0.0,
            "exposed_lgbm_ndcg@10": round(float(np.mean(exposed_ndcg_ranker)), 4) if exposed_ndcg_ranker else 0.0,
            "exposed_popularity_ndcg@10": round(float(np.mean(exposed_ndcg_pop)), 4) if exposed_ndcg_pop else 0.0,
        },
        "diversity": {
            "mmr_lambda": float(lambda_param),
            "mmr_candidate_pool": int(mmr_pool),
            "pre_mmr_ils": round(mean_pre_ils, 4),
            "post_mmr_ils": round(mean_post_ils, 4),
            "ils_reduction_pct": round(diversity_lift_pct, 2),
            "pre_mmr_category_coverage@10": round(float(np.mean(pre_cov_list)), 2) if pre_cov_list else 0.0,
            "post_mmr_category_coverage@10": round(float(np.mean(post_cov_list)), 2) if post_cov_list else 0.0,
        },
    }
