"""FastAPI service for the sequential recommender.

Endpoints:
  GET /health
  GET /recommend/{user_id}?k=10&model=gru        (model in {gru, svd, popularity})
  GET /compare/{user_id}?k=10                     (SVD and GRU side by side)

All trained artifacts (model weights, id maps) are loaded once at
startup via a lifespan handler, not per request. Cold-start routing
(Section 10) is applied automatically: unknown or low-interaction users
are served by the popularity fallback regardless of the requested model.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import List, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.config import load_config
from src.recommend import RecommenderService

ModelName = Literal["gru", "svd", "popularity"]

_service: RecommenderService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    print("[api] Loading models and artifacts...")
    _service = RecommenderService(load_config())
    print("[api] Ready.")
    yield
    _service = None


app = FastAPI(
    title="Sequential Recommendation System",
    description="SVD baseline vs. GRU next-item sequential recommender, MovieLens 100k.",
    version="1.0.0",
    lifespan=lifespan,
)


class RecommendationItem(BaseModel):
    item_id: int
    title: str
    score: float


class RecommendResponse(BaseModel):
    user_id: int
    model: str
    cold_start: bool
    recommendations: List[RecommendationItem]


class CompareResponse(BaseModel):
    user_id: int
    cold_start: bool
    svd: List[RecommendationItem]
    gru: List[RecommendationItem]


def _get_service() -> RecommenderService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Service not ready yet.")
    return _service


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: int,
    k: int = Query(10, ge=1, le=100),
    model: ModelName = Query("gru"),
) -> RecommendResponse:
    service = _get_service()
    result = service.recommend(user_id, k=k, model=model)
    return RecommendResponse(
        user_id=result["user_id"],
        model=result["model"],
        cold_start=result["cold_start"],
        recommendations=[
            RecommendationItem(item_id=r.item_id, title=r.title, score=r.score)
            for r in result["recommendations"]
        ],
    )


@app.get("/compare/{user_id}", response_model=CompareResponse)
def compare(user_id: int, k: int = Query(10, ge=1, le=100)) -> CompareResponse:
    service = _get_service()
    svd_result = service.recommend(user_id, k=k, model="svd")
    gru_result = service.recommend(user_id, k=k, model="gru")
    return CompareResponse(
        user_id=user_id,
        cold_start=svd_result["cold_start"],
        svd=[
            RecommendationItem(item_id=r.item_id, title=r.title, score=r.score)
            for r in svd_result["recommendations"]
        ],
        gru=[
            RecommendationItem(item_id=r.item_id, title=r.title, score=r.score)
            for r in gru_result["recommendations"]
        ],
    )


if __name__ == "__main__":
    import uvicorn

    cfg = load_config()
    uvicorn.run("app.api:app", host=cfg.serving.host, port=cfg.serving.port, reload=False)
