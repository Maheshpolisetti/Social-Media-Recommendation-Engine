"""Persist and reload trained Social Media Recommendation Engine artifacts."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from recsys.config import ARTIFACT_DIR
from recsys.data.vocab import Vocab
from recsys.ranking.features import RankerPriors
from recsys.retrieval.collab_social import CollabSocialRetriever
from recsys.retrieval.two_tower import TwoTowerModel


@dataclass(frozen=True)
class LoadedPipeline:
    model: TwoTowerModel
    vocab: Vocab
    priors: RankerPriors
    booster: lgb.Booster
    item_embeddings: np.ndarray
    item_ids: np.ndarray
    collab_retriever: CollabSocialRetriever
    meta: dict


def save_pipeline(
    directory: Path,
    model: TwoTowerModel,
    vocab: Vocab,
    priors: RankerPriors,
    booster: lgb.Booster,
    item_embeddings: np.ndarray,
    item_ids: np.ndarray,
    collab_retriever: CollabSocialRetriever,
    meta: dict,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "sizes": {
                "num_users": vocab.num_users,
                "num_items": vocab.num_items,
                "num_categories": vocab.num_categories,
                "num_duration_buckets": vocab.num_duration_buckets,
            },
        },
        directory / "two_tower.pt",
    )
    with open(directory / "vocab.pkl", "wb") as fh:
        pickle.dump(vocab, fh)
    with open(directory / "priors.pkl", "wb") as fh:
        pickle.dump(priors, fh)
    with open(directory / "collab_social.pkl", "wb") as fh:
        pickle.dump(collab_retriever, fh)
    booster.save_model(str(directory / "ranker.txt"))
    np.save(directory / "item_embeddings.npy", item_embeddings)
    np.save(directory / "item_ids.npy", item_ids)
    with open(directory / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)


def load_pipeline(directory: Path = ARTIFACT_DIR) -> LoadedPipeline:
    checkpoint = torch.load(directory / "two_tower.pt", map_location="cpu", weights_only=False)
    sizes = checkpoint["sizes"]
    model = TwoTowerModel(
        num_users=sizes["num_users"],
        num_items=sizes["num_items"],
        num_categories=sizes["num_categories"],
        num_duration_buckets=sizes["num_duration_buckets"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with open(directory / "vocab.pkl", "rb") as fh:
        vocab = pickle.load(fh)
    with open(directory / "priors.pkl", "rb") as fh:
        priors = pickle.load(fh)
    with open(directory / "collab_social.pkl", "rb") as fh:
        collab_retriever = pickle.load(fh)
    booster = lgb.Booster(model_file=str(directory / "ranker.txt"))
    item_embeddings = np.load(directory / "item_embeddings.npy")
    item_ids = np.load(directory / "item_ids.npy")
    with open(directory / "meta.json") as fh:
        meta = json.load(fh)
    return LoadedPipeline(
        model, vocab, priors, booster, item_embeddings, item_ids, collab_retriever, meta
    )
