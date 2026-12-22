"""Stage-2 LightGBM engagement ranker trained on real exposed skips."""
from __future__ import annotations

import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from recsys.config import (
    LGBM_EARLY_STOPPING_ROUNDS,
    LGBM_NUM_BOOST_ROUND,
    LGBM_PARAMS,
    RANKER_NEGATIVES_PER_POSITIVE,
)
from recsys.data.vocab import Vocab
from recsys.ranking.features import RankerPriors, build_features, feature_names
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.collab_social import CollabSocialRetriever


@dataclass(frozen=True)
class RankerReport:
    booster: lgb.Booster
    priors: RankerPriors
    val_auc: float
    train_seconds: float
    num_train_pairs: int
    best_iteration: int


def _pair_channel_scores(
    user_ids: np.ndarray,
    video_ids: np.ndarray,
    user_emb_map: dict[int, np.ndarray],
    content_index: ItemANNIndex,
    collab_retriever: CollabSocialRetriever,
    vocab: Vocab,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(user_ids)
    c_scores = np.zeros(n, dtype=np.float32)
    cf_scores = np.zeros(n, dtype=np.float32)
    in_both = np.zeros(n, dtype=np.float32)

    uf = collab_retriever.user_factors
    itf = collab_retriever.item_factors

    for i in range(n):
        u = int(user_ids[i])
        v = int(video_ids[i])
        u_vec = user_emb_map.get(u)
        v_vec = content_index.get_vector(v)
        if u_vec is not None and v_vec is not None:
            c_scores[i] = float(np.dot(u_vec, v_vec))

        u_idx = vocab.user2idx.get(u, 0)
        i_idx = vocab.item2idx.get(v, 0)
        if 0 < u_idx < uf.shape[0] and 0 < i_idx < itf.shape[0]:
            cf_scores[i] = float(np.dot(uf[u_idx], itf[i_idx]))

        if c_scores[i] > 0.0 and cf_scores[i] > 0.0:
            in_both[i] = 1.0
    return c_scores, cf_scores, in_both


def build_training_pairs(
    interactions: pd.DataFrame,
    user_emb_map: dict[int, np.ndarray],
    content_index: ItemANNIndex,
    collab_retriever: CollabSocialRetriever,
    vocab: Vocab,
    priors: RankerPriors,
    max_positives: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (X, y) pairs using engaged positives vs. real exposed skips."""
    positives = interactions[interactions["engaged"] == 1]
    negatives_pool = interactions[interactions["engaged"] == 0]
    if max_positives and len(positives) > max_positives:
        positives = positives.sample(n=max_positives, random_state=seed)

    n_neg = min(len(negatives_pool), len(positives) * RANKER_NEGATIVES_PER_POSITIVE)
    negatives = negatives_pool.sample(n=n_neg, random_state=seed) if n_neg else negatives_pool

    combined = pd.concat([positives, negatives], ignore_index=True)
    y = np.concatenate(
        [np.ones(len(positives), dtype=np.float32), np.zeros(len(negatives), dtype=np.float32)]
    )

    u_arr = combined["user_id"].to_numpy()
    v_arr = combined["video_id"].to_numpy()
    c_scores, cf_scores, in_both = _pair_channel_scores(
        u_arr, v_arr, user_emb_map, content_index, collab_retriever, vocab
    )
    X = build_features(u_arr, v_arr, c_scores, cf_scores, in_both, priors, collab_retriever)
    return X, y


def train_ranker(
    train: pd.DataFrame,
    val: pd.DataFrame,
    user_emb_map: dict[int, np.ndarray],
    content_index: ItemANNIndex,
    collab_retriever: CollabSocialRetriever,
    vocab: Vocab,
    max_positives: int,
    seed: int = 42,
) -> RankerReport:
    """Fit LightGBM binary ranker with early stopping on temporal validation."""
    priors = RankerPriors.from_train(train, vocab)
    x_train, y_train = build_training_pairs(
        train, user_emb_map, content_index, collab_retriever, vocab, priors, max_positives, seed
    )
    val_max = max(1, max_positives // 5)
    x_val, y_val = build_training_pairs(
        val, user_emb_map, content_index, collab_retriever, vocab, priors, val_max, seed + 1
    )

    train_set = lgb.Dataset(x_train, label=y_train, feature_name=feature_names())
    val_set = lgb.Dataset(x_val, label=y_val, reference=train_set)

    params = dict(LGBM_PARAMS)
    params["seed"] = seed

    start = time.time()
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(LGBM_EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    train_seconds = time.time() - start
    best_iter = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
    val_pred = booster.predict(x_val, num_iteration=best_iter)
    val_auc = float(roc_auc_score(y_val, val_pred)) if len(np.unique(y_val)) > 1 else 0.5

    return RankerReport(
        booster=booster,
        priors=priors,
        val_auc=val_auc,
        train_seconds=train_seconds,
        num_train_pairs=len(y_train),
        best_iteration=int(best_iter),
    )


def score_batch(
    booster: lgb.Booster,
    user_ids: np.ndarray,
    video_ids: np.ndarray,
    content_scores: np.ndarray,
    collab_scores: np.ndarray,
    in_both_flags: np.ndarray,
    priors: RankerPriors,
    collab_retriever: CollabSocialRetriever | None = None,
) -> np.ndarray:
    """Predict P(engage) in a single batched LightGBM call."""
    if len(video_ids) == 0:
        return np.empty(0, dtype=np.float32)
    feats = build_features(
        user_ids, video_ids, content_scores, collab_scores, in_both_flags, priors, collab_retriever
    )
    num_iter = booster.best_iteration if booster.best_iteration and booster.best_iteration > 0 else None
    return np.asarray(booster.predict(feats, num_iteration=num_iter), dtype=np.float32)
