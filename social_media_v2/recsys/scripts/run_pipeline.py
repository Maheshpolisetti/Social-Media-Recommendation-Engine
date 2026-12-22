"""End-to-end 3-stage Social Media Recommendation pipeline entrypoint.

Stages:
  1. Dual-Channel Retrieval (200 Content ANN + 200 Collaborative/Follow-to-Followers)
  2. LightGBM Ranker (trained on exposed skips & dual-channel/graph features)
  3. MMR Diversity Re-Ranking (min-max normalized Top-50 -> final Top-10)

Uses strictly local data/artifacts (no external dataset downloads).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import time

import numpy as np

from recsys.artifacts import save_pipeline
from recsys.config import (
    ARTIFACT_DIR,
    COLLAB_POOL_SIZE,
    CONTENT_POOL_SIZE,
    EPOCHS,
    MAX_RANKER_POSITIVES,
    MAX_TRAIN_POSITIVES,
    MIN_ITEM_INTERACTIONS,
    MMR_CANDIDATE_POOL,
    MMR_LAMBDA,
    RESULTS_DIR,
    WATCH_RATIO_POSITIVE_THRESHOLD,
    Paths,
    set_seeds,
)
from recsys.data.loader import load_interactions
from recsys.data.split import split_stats, temporal_split
from recsys.data.vocab import build_vocab
from recsys.eval.run_eval import evaluate_full_pipeline
from recsys.ranking.ranker import train_ranker
from recsys.retrieval.ann_index import ItemANNIndex
from recsys.retrieval.collab_social import CollabSocialRetriever
from recsys.retrieval.train import compute_item_embeddings, compute_user_embeddings, train_two_tower
from recsys.serving.latency import measure_latency
from recsys.serving.service import RecommenderService


def _filter_rare_items(train, min_interactions: int):
    counts = train.groupby("video_id").size()
    keep = set(counts[counts >= min_interactions].index)
    return train[train["video_id"].isin(keep)].reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Social Media 3-Stage Recommendation Engine")
    p.add_argument("--source", default="kuairec", choices=["kuairec", "postgres"])
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--max-train-positives", type=int, default=MAX_TRAIN_POSITIVES)
    p.add_argument("--max-ranker-positives", type=int, default=MAX_RANKER_POSITIVES)
    p.add_argument("--mmr-lambda", type=float, default=MMR_LAMBDA)
    p.add_argument("--mmr-pool", type=int, default=MMR_CANDIDATE_POOL)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seeds(args.seed)
    Paths().ensure()
    run_start = time.time()
    run_date = dt.date.today().isoformat()

    print(f"[1/5] Loading local '{args.source}' interactions + social graph ...")
    df, follows = load_interactions(source=args.source)
    split = temporal_split(df)
    stats = split_stats(split)

    train = _filter_rare_items(split.train, MIN_ITEM_INTERACTIONS)
    vocab = build_vocab(train, df)

    train_pos = train[train["engaged"] == 1]
    if args.max_train_positives and len(train_pos) > args.max_train_positives:
        train_pos = train_pos.sample(n=args.max_train_positives, random_state=args.seed)

    print(f"[2/5] Training Two-Tower content encoder ({args.epochs} epochs, {vocab.num_items:,} items) ...")
    tt = train_two_tower(train_pos, vocab, epochs=args.epochs, seed=args.seed)
    warm_item_ids = np.array(sorted(vocab.item2idx.keys()), dtype=np.int64)
    item_emb = compute_item_embeddings(tt.model, vocab, warm_item_ids)
    content_index = ItemANNIndex(item_emb, warm_item_ids)

    warm_user_ids = np.array(sorted(vocab.user2idx.keys()), dtype=np.int64)
    user_embs = compute_user_embeddings(tt.model, vocab, warm_user_ids)
    user_emb_map = {int(u): user_embs[i] for i, u in enumerate(warm_user_ids)}

    print("[2b/5] Fitting Collaborative (ALS) + Follow-to-Followers social graph retriever ...")
    collab_retriever = CollabSocialRetriever.fit(train, vocab, follows=follows, seed=args.seed)

    print("[3/5] Training Stage-2 LightGBM ranker ...")
    rr = train_ranker(
        train,
        split.val,
        user_emb_map,
        content_index,
        collab_retriever,
        vocab,
        max_positives=args.max_ranker_positives,
        seed=args.seed,
    )

    meta = {
        "dataset": f"local:{args.source}",
        "run_date": run_date,
        "watch_ratio_positive_threshold": WATCH_RATIO_POSITIVE_THRESHOLD,
        "content_pool_size": CONTENT_POOL_SIZE,
        "collab_pool_size": COLLAB_POOL_SIZE,
        "mmr_lambda": args.mmr_lambda,
        "mmr_pool": args.mmr_pool,
        "epochs": args.epochs,
        "seed": args.seed,
        "num_items_indexed": int(len(warm_item_ids)),
    }
    save_pipeline(
        ARTIFACT_DIR,
        tt.model,
        vocab,
        rr.priors,
        rr.booster,
        item_emb,
        warm_item_ids,
        collab_retriever,
        meta,
    )

    print("[4/5] Evaluating Dual-Channel Retrieval -> LightGBM -> MMR Diversity ...")
    eval_metrics = evaluate_full_pipeline(
        train=train,
        test=split.test,
        vocab=vocab,
        user_emb_map=user_emb_map,
        content_index=content_index,
        collab_retriever=collab_retriever,
        booster=rr.booster,
        priors=rr.priors,
        lambda_param=args.mmr_lambda,
        mmr_pool=args.mmr_pool,
    )

    print("[5/5] Measuring end-to-end 3-stage latency ...")
    service = RecommenderService.from_artifacts(ARTIFACT_DIR)
    latency = measure_latency(service)

    results = {
        "meta": {
            **meta,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "total_pipeline_seconds": round(time.time() - run_start, 1),
            "two_tower_train_seconds": round(tt.train_seconds, 1),
            "ranker_train_seconds": round(rr.train_seconds, 1),
            "val_auc": round(rr.val_auc, 4),
        },
        "split_stats": stats,
        **eval_metrics,
        "latency": latency,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in (RESULTS_DIR / f"metrics_{run_date}.json", RESULTS_DIR / "latest.json"):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
