"""Two-tower neural encoder for Stage-1 content/behavioral retrieval."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.config import EMBEDDING_DIM, HIDDEN_DIM, IN_BATCH_TEMPERATURE, UNKNOWN_ID


class UserTower(nn.Module):
    """Maps a user ID to an L2-normalized embedding."""

    def __init__(self, num_users: int, embedding_dim: int = EMBEDDING_DIM):
        super().__init__()
        self.id_embedding = nn.Embedding(num_users, embedding_dim, padding_idx=UNKNOWN_ID)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, embedding_dim),
        )

    def forward(self, user_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(self.id_embedding(user_ids)), dim=-1)


class ItemTower(nn.Module):
    """Fuses item ID + content (category, duration bucket) into a unit vector."""

    def __init__(
        self,
        num_items: int,
        num_categories: int,
        num_duration_buckets: int,
        embedding_dim: int = EMBEDDING_DIM,
    ):
        super().__init__()
        self.id_embedding = nn.Embedding(num_items, embedding_dim, padding_idx=UNKNOWN_ID)
        self.category_embedding = nn.Embedding(num_categories, embedding_dim, padding_idx=UNKNOWN_ID)
        self.duration_embedding = nn.Embedding(num_duration_buckets, embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 3, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, embedding_dim),
        )

    def forward(
        self,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        duration_buckets: torch.Tensor,
    ) -> torch.Tensor:
        parts = torch.cat(
            [
                self.id_embedding(item_ids),
                self.category_embedding(category_ids),
                self.duration_embedding(duration_buckets),
            ],
            dim=-1,
        )
        return F.normalize(self.mlp(parts), dim=-1)


class TwoTowerModel(nn.Module):
    """Couples user and item towers with logQ-corrected in-batch softmax loss."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_categories: int,
        num_duration_buckets: int,
        embedding_dim: int = EMBEDDING_DIM,
    ):
        super().__init__()
        self.user_tower = UserTower(num_users, embedding_dim)
        self.item_tower = ItemTower(num_items, num_categories, num_duration_buckets, embedding_dim)
        self.temperature = IN_BATCH_TEMPERATURE

    def item_embeddings(
        self,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        duration_buckets: torch.Tensor,
    ) -> torch.Tensor:
        return self.item_tower(item_ids, category_ids, duration_buckets)

    def user_embeddings(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids)

    def in_batch_loss(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        duration_buckets: torch.Tensor,
        item_log_freq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = user_ids.size(0)
        user_vec = self.user_embeddings(user_ids)
        item_vec = self.item_embeddings(item_ids, category_ids, duration_buckets)
        logits = (user_vec @ item_vec.t()) / self.temperature

        if item_log_freq is not None:
            logits = logits - item_log_freq.unsqueeze(0)

        same_item = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
        diagonal = torch.eye(batch_size, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(same_item & ~diagonal, float("-inf"))

        targets = torch.arange(batch_size, device=logits.device)
        return F.cross_entropy(logits, targets)
