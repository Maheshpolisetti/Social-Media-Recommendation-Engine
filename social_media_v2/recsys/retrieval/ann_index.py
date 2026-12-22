"""Approximate Nearest Neighbor (ANN) index over normalized item embeddings.

Supports FAISS (``IndexFlatIP``) when explicitly enabled and installed, with an
exact NumPy inner-product fallback exposing the same API. Supports optional
seen-item exclusion so users are not recommended items they already consumed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

_BACKEND_CHOICE = os.environ.get("RECSYS_ANN_BACKEND", "auto").lower()

_FAISS_AVAILABLE = False
if _BACKEND_CHOICE in ("auto", "faiss"):
    try:
        import faiss  # type: ignore

        faiss.omp_set_num_threads(1)
        _FAISS_AVAILABLE = True
    except Exception:
        _FAISS_AVAILABLE = False


@dataclass(frozen=True)
class SearchResult:
    indices: np.ndarray  # shape (n_queries, k), external item IDs
    scores: np.ndarray   # shape (n_queries, k), cosine / inner-product scores


class ItemANNIndex:
    """Cosine / inner-product ANN index over L2-normalized item vectors."""

    def __init__(self, embeddings: np.ndarray, item_ids: np.ndarray):
        if embeddings.shape[0] != item_ids.shape[0]:
            raise ValueError("embeddings and item_ids must have the same length")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-9, norms, 1.0)
        self._embeddings = np.ascontiguousarray((embeddings / safe_norms).astype("float32"))
        self._item_ids = np.asarray(item_ids, dtype=np.int64)
        self._id_to_row = {int(iid): idx for idx, iid in enumerate(self._item_ids)}
        self._dim = self._embeddings.shape[1]
        self.backend = "faiss" if _FAISS_AVAILABLE else "numpy"
        self._index = self._build()

    def _build(self):
        if _FAISS_AVAILABLE:
            index = faiss.IndexFlatIP(self._dim)
            index.add(self._embeddings)
            return index
        return None

    @property
    def size(self) -> int:
        return int(self._item_ids.shape[0])

    @property
    def item_ids(self) -> np.ndarray:
        return self._item_ids

    def get_vector(self, item_id: int) -> np.ndarray | None:
        row = self._id_to_row.get(int(item_id))
        return None if row is None else self._embeddings[row]

    def search(
        self,
        queries: np.ndarray,
        k: int,
        exclude_ids: list[set[int]] | None = None,
    ) -> SearchResult:
        """Return top-k item IDs and scores per query vector.

        If ``exclude_ids`` is given (one set of seen item IDs per query row),
        those items are masked out before selecting top-k.
        """
        q = np.ascontiguousarray(queries.astype("float32"))
        q_norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(q_norms > 1e-9, q_norms, 1.0)

        k_eff = min(k, self.size)
        if k_eff <= 0:
            return SearchResult(
                indices=np.empty((q.shape[0], 0), dtype=np.int64),
                scores=np.empty((q.shape[0], 0), dtype=np.float32),
            )

        if _FAISS_AVAILABLE and exclude_ids is None:
            scores, rows = self._index.search(q, k_eff)
            return SearchResult(indices=self._item_ids[rows], scores=scores)

        sims = q @ self._embeddings.T  # (n_queries, n_items)
        if exclude_ids is not None:
            for i, seen in enumerate(exclude_ids):
                if not seen:
                    continue
                for iid in seen:
                    row = self._id_to_row.get(int(iid))
                    if row is not None:
                        sims[i, row] = -1e9

        if k_eff == self.size:
            rows = np.argsort(-sims, axis=1)
            scores = np.take_along_axis(sims, rows, axis=1)
        else:
            rows = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
            part_scores = np.take_along_axis(sims, rows, axis=1)
            order = np.argsort(-part_scores, axis=1)
            rows = np.take_along_axis(rows, order, axis=1)
            scores = np.take_along_axis(part_scores, order, axis=1)
        return SearchResult(indices=self._item_ids[rows], scores=scores)
