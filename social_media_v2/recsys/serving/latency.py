"""In-process latency benchmark for the 3-stage Social Media Recommendation Engine."""
from __future__ import annotations

import time

import numpy as np

from recsys.config import DEFAULT_RECOMMEND_K
from recsys.serving.service import RecommenderService


def measure_latency(
    service: RecommenderService,
    num_requests: int = 200,
    k: int = DEFAULT_RECOMMEND_K,
    seed: int = 42,
    warmup: int = 20,
) -> dict:
    known_users = list(service._p.vocab.user2idx.keys())  # noqa: SLF001
    if not known_users:
        return {"num_requests": 0, "ann_backend": service.ann_backend}
    rng = np.random.default_rng(seed)
    sample = rng.choice(known_users, size=num_requests + warmup, replace=True)

    latencies_ms: list[float] = []
    for i, user in enumerate(sample):
        start = time.perf_counter()
        service.recommend(int(user), k=k, use_mmr=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if i >= warmup:
            latencies_ms.append(elapsed_ms)

    arr = np.asarray(latencies_ms)
    return {
        "num_requests": int(num_requests),
        "recommend_k": int(k),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "latency_mean_ms": round(float(np.mean(arr)), 2),
        "ann_backend": service.ann_backend,
    }
