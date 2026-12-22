"""Training and inference helpers for the Two-Tower content encoder."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from recsys.config import BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, set_seeds
from recsys.data.vocab import Vocab
from recsys.retrieval.two_tower import TwoTowerModel


@dataclass(frozen=True)
class TrainReport:
    model: TwoTowerModel
    epoch_losses: list[float]
    train_seconds: float
    num_positives: int


def _item_log_freq(item_idx: np.ndarray, num_items: int) -> np.ndarray:
    counts = np.bincount(item_idx, minlength=num_items).astype("float64")
    probs = counts / max(counts.sum(), 1.0)
    return np.log(np.clip(probs, 1e-12, None)).astype("float32")


def _positive_tensors(train_pos: pd.DataFrame, vocab: Vocab) -> tuple[TensorDataset, np.ndarray]:
    user_idx = vocab.map_users(train_pos["user_id"].to_numpy())
    item_idx = vocab.map_items(train_pos["video_id"].to_numpy())
    cat_idx, dur_bucket = vocab.item_content(train_pos["video_id"].to_numpy())
    dataset = TensorDataset(
        torch.from_numpy(user_idx),
        torch.from_numpy(item_idx),
        torch.from_numpy(cat_idx),
        torch.from_numpy(dur_bucket),
    )
    return dataset, _item_log_freq(item_idx, vocab.num_items)


def train_two_tower(
    train_pos: pd.DataFrame,
    vocab: Vocab,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
) -> TrainReport:
    set_seeds(seed)
    model = TwoTowerModel(
        num_users=vocab.num_users,
        num_items=vocab.num_items,
        num_categories=vocab.num_categories,
        num_duration_buckets=vocab.num_duration_buckets,
    )
    dataset, item_log_freq = _positive_tensors(train_pos, vocab)
    log_freq_tensor = torch.from_numpy(item_log_freq)
    effective_batch = min(batch_size, max(2, len(dataset)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=effective_batch, shuffle=True, drop_last=True, generator=generator
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    model.train()
    epoch_losses: list[float] = []
    start = time.time()
    for _ in range(epochs):
        batch_losses = []
        for users, items, cats, durs in loader:
            optimizer.zero_grad()
            loss = model.in_batch_loss(users, items, cats, durs, log_freq_tensor[items])
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))
        epoch_losses.append(float(np.mean(batch_losses)) if batch_losses else float("nan"))
    return TrainReport(
        model=model,
        epoch_losses=epoch_losses,
        train_seconds=time.time() - start,
        num_positives=len(dataset),
    )


@torch.no_grad()
def compute_item_embeddings(model: TwoTowerModel, vocab: Vocab, video_ids: np.ndarray) -> np.ndarray:
    model.eval()
    item_idx = torch.from_numpy(vocab.map_items(video_ids))
    cat_idx, dur_bucket = vocab.item_content(video_ids)
    emb = model.item_embeddings(item_idx, torch.from_numpy(cat_idx), torch.from_numpy(dur_bucket))
    return emb.cpu().numpy().astype("float32")


@torch.no_grad()
def compute_user_embeddings(model: TwoTowerModel, vocab: Vocab, user_ids: np.ndarray) -> np.ndarray:
    model.eval()
    user_idx = torch.from_numpy(vocab.map_users(user_ids))
    return model.user_embeddings(user_idx).cpu().numpy().astype("float32")
