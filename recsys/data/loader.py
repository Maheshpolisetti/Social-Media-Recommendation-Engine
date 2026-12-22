"""Load interaction logs and social graph edges from local artifacts only.

Supported local sources (no external downloads, no synthetic fallbacks):
  * ``kuairec``  -> local CSVs under ``data/KuaiRec/data/``
  * ``postgres`` -> live PostgreSQL database with the social media schema
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import pandas as pd

from recsys.config import KUAIREC_DIR, WATCH_RATIO_POSITIVE_THRESHOLD

_BIG_MATRIX = "big_matrix.csv"
_SMALL_MATRIX = "small_matrix.csv"
_ITEM_CATEGORIES = "item_categories.csv"
_SOCIAL_NETWORK = "social_network.csv"


def _resolve_matrix_path(kuairec_dir: Path, matrix_file: str | None = None) -> Path:
    """Resolve a local KuaiRec matrix CSV under ``kuairec_dir`` or repo root."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates: list[Path] = []
    if matrix_file:
        p = Path(matrix_file)
        if p.is_absolute():
            candidates.extend([p, p / p.name])
        else:
            candidates.extend([
                kuairec_dir / p,
                repo_root / p,
                repo_root / p.name / p.name,
            ])
    else:
        candidates.extend([
            kuairec_dir / _BIG_MATRIX,
            kuairec_dir / _SMALL_MATRIX,
            repo_root / _SMALL_MATRIX / _SMALL_MATRIX,
            repo_root / _SMALL_MATRIX,
        ])
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Local interaction matrix not found (searched: {searched}). "
        "Downloads are disabled."
    )


def _parse_categories(feat: str) -> list[int]:
    """Parse category list strings (e.g. '[27, 9]') into 1-indexed category IDs."""
    try:
        parsed = ast.literal_eval(feat)
        if isinstance(parsed, (list, tuple)) and parsed:
            return [int(c) + 1 for c in parsed]
    except (ValueError, SyntaxError):
        pass
    return [0]


def _first_category(feat: str) -> int:
    return _parse_categories(feat)[0]


def load_kuairec_local(
    kuairec_dir: Path = KUAIREC_DIR,
    matrix_file: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load locally available KuaiRec CSVs and optional social network edges.

    Returns ``(interactions_df, follows_df)``. Raises FileNotFoundError if the
    local matrix CSV is not present (never triggers network downloads).
    """
    matrix_path = _resolve_matrix_path(kuairec_dir, matrix_file=matrix_file)
    cat_path = matrix_path.parent / _ITEM_CATEGORIES
    if not cat_path.exists():
        cat_path = kuairec_dir / _ITEM_CATEGORIES

    df = pd.read_csv(
        matrix_path,
        usecols=["user_id", "video_id", "timestamp", "watch_ratio", "video_duration"],
    ).rename(columns={"video_duration": "video_duration_ms"})

    if cat_path.exists():
        cats = pd.read_csv(cat_path)
        cats["category"] = cats["feat"].map(_first_category)
        df = df.merge(cats[["video_id", "category"]], on="video_id", how="left")
        df["category"] = df["category"].fillna(0).astype("int64")
    else:
        df["category"] = 0

    df["author_id"] = -1  # populated when creator metadata is available

    follows_path = kuairec_dir / _SOCIAL_NETWORK
    if follows_path.exists():
        follows = pd.read_csv(follows_path)
        if "friend_list" in follows.columns and "user_id" in follows.columns:
            edges = []
            for row in follows.itertuples(index=False):
                try:
                    friends = ast.literal_eval(str(row.friend_list))
                    for fid in friends:
                        if int(fid) != int(row.user_id):
                            edges.append((int(row.user_id), int(fid)))
                except (ValueError, SyntaxError):
                    continue
            follows_df = pd.DataFrame(edges, columns=["follower_id", "followee_id"])
        else:
            follows_df = pd.DataFrame(columns=["follower_id", "followee_id"])
    else:
        follows_df = pd.DataFrame(columns=["follower_id", "followee_id"])

    return _finalize(df), follows_df


def load_postgres(database_url: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load interactions and follows directly from the PostgreSQL social schema."""
    import psycopg2

    url = database_url or os.getenv("DATABASE_URL") or "postgresql://postgres:postgres@localhost:5432/social_media"
    with psycopg2.connect(url, connect_timeout=5) as conn:
        interactions = pd.read_sql(
            """
            WITH events AS (
                SELECT pl.user_id, pl.post_id AS video_id,
                       EXTRACT(EPOCH FROM pl.created_at) AS timestamp,
                       2.0::float AS watch_ratio
                FROM post_likes pl
                UNION ALL
                SELECT c.user_id, c.post_id AS video_id,
                       EXTRACT(EPOCH FROM c.created_at) AS timestamp,
                       2.5::float AS watch_ratio
                FROM comments c
                UNION ALL
                SELECT b.user_id, b.post_id AS video_id,
                       EXTRACT(EPOCH FROM b.created_at) AS timestamp,
                       3.0::float AS watch_ratio
                FROM bookmarks b
            )
            SELECT e.user_id, e.video_id, e.timestamp, e.watch_ratio,
                   30000.0::float AS video_duration_ms,
                   COALESCE(MIN(pt.hashtag_id), 0) AS category,
                   p.user_id AS author_id
            FROM events e
            JOIN post p ON p.post_id = e.video_id
            LEFT JOIN post_tags pt ON pt.post_id = e.video_id
            WHERE p.deleted_at IS NULL
            GROUP BY e.user_id, e.video_id, e.timestamp, e.watch_ratio, p.user_id
            ORDER BY e.timestamp ASC;
            """,
            conn,
        )
        follows_df = pd.read_sql(
            "SELECT follower_id, followee_id FROM follows;",
            conn,
        )
    return _finalize(interactions), follows_df


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the binary engagement label, drop invalid rows, and sort by time."""
    df = df[df["timestamp"] > 0].copy()
    df["engaged"] = (df["watch_ratio"] >= WATCH_RATIO_POSITIVE_THRESHOLD).astype("int64")
    df["user_id"] = df["user_id"].astype("int64")
    df["video_id"] = df["video_id"].astype("int64")
    df["category"] = df["category"].fillna(0).astype("int64")
    if "author_id" not in df.columns:
        df["author_id"] = -1
    df["author_id"] = df["author_id"].fillna(-1).astype("int64")
    df["timestamp"] = df["timestamp"].astype("float64")
    return df.sort_values("timestamp").reset_index(drop=True)


def load_interactions(source: str = "kuairec", **kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dispatch strictly to local data sources (no downloads, no synthetic data)."""
    if source == "kuairec":
        return load_kuairec_local(**kwargs)
    if source == "postgres":
        return load_postgres(**kwargs)
    raise ValueError(f"Unknown source '{source}'. Expected 'kuairec' or 'postgres'.")
