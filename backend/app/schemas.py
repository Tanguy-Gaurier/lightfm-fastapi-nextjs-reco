from typing import List, Optional

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    user_id: int = Field(..., description="Original visitor/customer id")
    k: int = Field(10, ge=1, le=100)
    filter_seen: bool = True
    include_features: bool = True
    max_features: int = Field(5, ge=1, le=20)


class RecommendResponse(BaseModel):
    user_id: int
    recommendations: list[int]
    scores: list[float]
    explanations: Optional[List[List[str]]] = None


class PopularResponse(BaseModel):
    recommendations: list[int]
    scores: list[float]


class MetricsResponse(BaseModel):
    precision_at_10: Optional[float] = None
    recall_at_10: Optional[float] = None
    n_users: Optional[int] = None
    n_items: Optional[int] = None
    n_interactions: Optional[int] = None
