"""FastAPI serving layer for the Social Media Recommendation Engine."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from recsys.config import ARTIFACT_DIR, DEFAULT_RECOMMEND_K
from recsys.serving.service import RecommenderService

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if (ARTIFACT_DIR / "two_tower.pt").exists() and (ARTIFACT_DIR / "collab_social.pkl").exists():
        _state["service"] = RecommenderService.from_artifacts(ARTIFACT_DIR)
    else:
        _state["service"] = None
    yield
    _state.clear()


app = FastAPI(title="Social Media Recommendation Engine", lifespan=lifespan)


def _service() -> RecommenderService:
    service = _state.get("service")
    if service is None:
        raise HTTPException(status_code=503, detail="model artifacts not loaded")
    return service


@app.get("/health")
def health() -> dict:
    service = _state.get("service")
    return {
        "status": "ok",
        "model_loaded": service is not None,
        "ann_backend": service.ann_backend if service else None,
        "dataset": service.meta.get("dataset") if service else None,
    }


@app.get("/recommend")
def recommend(
    user: int = Query(..., description="user id"),
    k: int = Query(DEFAULT_RECOMMEND_K, ge=1, le=200, description="number of items"),
    use_mmr: bool = Query(True, description="apply Stage-3 MMR diversity re-ranking"),
) -> dict:
    service = _service()
    res = service.recommend_with_metrics(user_id=user, k=k, use_mmr=use_mmr)
    return {
        "user": user,
        "known_user": service.is_known_user(user),
        "count": len(res.recommendations),
        "candidate_pool_size": res.candidate_pool_size,
        "diversity": {
            "pre_mmr_ils": round(res.pre_mmr_ils, 4),
            "post_mmr_ils": round(res.post_mmr_ils, 4),
            "category_coverage@10": res.category_coverage_at_10,
        },
        "recommendations": [
            {
                "video_id": r.video_id,
                "rank": r.rank,
                "score": round(r.score, 6),
                "ranker_score": round(r.ranker_score, 6),
                "norm_score": round(r.norm_score, 6),
                "content_score": round(r.content_score, 6),
                "collab_score": round(r.collab_score, 6),
                "source": r.source,
            }
            for r in res.recommendations
        ],
    }
