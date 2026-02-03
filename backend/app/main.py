from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import json
import os
from typing import Optional

from .reco import (
    load_artifacts,
    most_popular,
    recommend_for_user,
    recommend_with_explanations,
)
from .schemas import MetricsResponse, PopularResponse, RecommendRequest, RecommendResponse

app = FastAPI(title="Reco Engine API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

artifacts = None
metrics_cache: Optional[dict] = None


@app.on_event("startup")
def _load_artifacts() -> None:
    global artifacts
    try:
        artifacts = load_artifacts()
    except FileNotFoundError:
        artifacts = None
    _load_metrics()


def _load_metrics() -> None:
    global metrics_cache
    artifact_dir = os.getenv("RECO_ARTIFACT_DIR", "./artifacts")
    metrics_path = os.path.join(artifact_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_cache = json.load(f)
    else:
        metrics_cache = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": artifacts is not None}


@app.get("/popular", response_model=PopularResponse)
def popular(k: int = 10) -> PopularResponse:
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")
    recs = most_popular(artifacts, k)
    items, scores = zip(*recs) if recs else ([], [])
    return PopularResponse(recommendations=list(items), scores=list(scores))


@app.post("/recommend/user", response_model=RecommendResponse)
def recommend_user(req: RecommendRequest) -> RecommendResponse:
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")
    if req.include_features:
        recs, explanations = recommend_with_explanations(
            artifacts,
            user_id=req.user_id,
            k=req.k,
            filter_seen=req.filter_seen,
            max_features=req.max_features,
        )
    else:
        recs = recommend_for_user(
            artifacts,
            user_id=req.user_id,
            k=req.k,
            filter_seen=req.filter_seen,
        )
        explanations = None

    items, scores = zip(*recs) if recs else ([], [])
    return RecommendResponse(
        user_id=req.user_id,
        recommendations=list(items),
        scores=list(scores),
        explanations=explanations,
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    if metrics_cache is None:
        return MetricsResponse()
    return MetricsResponse(**metrics_cache)
