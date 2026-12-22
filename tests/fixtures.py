"""In-memory deterministic unit-test fixtures (used exclusively by pytest)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def unit_test_interactions_and_graph(
    num_users: int = 80,
    num_items: int = 240,
    num_clusters: int = 6,
    interactions_per_user: int = 35,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a small deterministic clustered interaction log + follow graph."""
    rng = np.random.default_rng(seed)
    user_cluster = rng.integers(0, num_clusters, size=num_users)
    item_cluster = np.arange(num_items) % num_clusters
    item_author = np.arange(num_items) % num_users
    item_duration = rng.uniform(5000.0, 60000.0, size=num_items)

    rows = []
    ts_base = 1_700_000_000.0
    step = 0
    for u in range(num_users):
        same = np.where(item_cluster == user_cluster[u])[0]
        other = np.where(item_cluster != user_cluster[u])[0]
        for _ in range(interactions_per_user):
            step += 1
            if rng.random() < 0.72:
                v = int(rng.choice(same))
                wr = float(rng.uniform(2.0, 4.5)) if rng.random() < 0.6 else float(rng.uniform(0.2, 1.5))
            else:
                v = int(rng.choice(other))
                wr = float(rng.uniform(2.0, 3.5)) if rng.random() < 0.1 else float(rng.uniform(0.1, 1.3))
            rows.append(
                (
                    u + 1,
                    v + 1,
                    ts_base + step * 10.0,
                    wr,
                    float(item_duration[v]),
                    int(item_cluster[v]) + 1,
                    int(item_author[v]) + 1,
                    1 if wr >= 2.0 else 0,
                )
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "video_id",
            "timestamp",
            "watch_ratio",
            "video_duration_ms",
            "category",
            "author_id",
            "engaged",
        ],
    ).sort_values("timestamp").reset_index(drop=True)

    # Create directed follow edges within clusters plus cross-cluster bridges.
    edges = []
    for u in range(num_users):
        peers = np.where((user_cluster == user_cluster[u]) & (np.arange(num_users) != u))[0]
        chosen = rng.choice(peers, size=min(4, len(peers)), replace=False) if len(peers) else []
        for p in chosen:
            edges.append((u + 1, int(p) + 1))
    follows = pd.DataFrame(edges, columns=["follower_id", "followee_id"])
    return df, follows
