from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
from lightfm import LightFM
from scipy.sparse import csr_matrix


@dataclass
class RecoArtifacts:
    model: LightFM
    user_id_map: Dict[int, int]
    item_id_map: Dict[int, int]
    item_id_list: List[int]
    item_popularity: np.ndarray
    user_items: csr_matrix
    item_features: csr_matrix
    item_features_map: Dict[int, List[str]]
    feature_idf: Dict[str, float]


def load_artifacts(artifact_dir: Optional[str] = None) -> RecoArtifacts:
    artifact_dir = artifact_dir or os.getenv("RECO_ARTIFACT_DIR", "./artifacts")
    path = os.path.join(artifact_dir, "artifacts.pkl")
    with open(path, "rb") as f:
        data = pickle.load(f)

    return RecoArtifacts(
        model=data["model"],
        user_id_map=data["user_id_map"],
        item_id_map=data["item_id_map"],
        item_id_list=data["item_id_list"],
        item_popularity=data["item_popularity"],
        user_items=data["user_items"],
        item_features=data["item_features"],
        item_features_map=data.get("item_features_map", {}),
        feature_idf=data.get("feature_idf", {}),
    )


def most_popular(artifacts: RecoArtifacts, k: int) -> list[tuple[int, float]]:
    scores = artifacts.item_popularity
    top_idx = np.argsort(-scores)[:k]
    return [(artifacts.item_id_list[i], float(scores[i])) for i in top_idx]


def recommend_for_user(
    artifacts: RecoArtifacts,
    user_id: int,
    k: int,
    filter_seen: bool = True,
) -> list[tuple[int, float]]:
    user_idx = artifacts.user_id_map.get(user_id)
    if user_idx is None:
        return most_popular(artifacts, k)

    item_indices = np.arange(len(artifacts.item_id_list))
    scores = artifacts.model.predict(
        user_idx, item_indices, item_features=artifacts.item_features
    )

    if filter_seen:
        seen = artifacts.user_items[user_idx].indices
        scores[seen] = -np.inf

    top_idx = np.argsort(-scores)[:k]
    return [(artifacts.item_id_list[i], float(scores[i])) for i in top_idx]


def explain_item(
    artifacts: RecoArtifacts, item_id: int, max_features: int
) -> list[str]:
    features = artifacts.item_features_map.get(item_id, [])
    if not features:
        return []
    scored = sorted(
        features,
        key=lambda feat: artifacts.feature_idf.get(feat, 0.0),
        reverse=True,
    )
    return scored[:max_features]


def recommend_with_explanations(
    artifacts: RecoArtifacts,
    user_id: int,
    k: int,
    filter_seen: bool,
    max_features: int,
):
    recs = recommend_for_user(
        artifacts,
        user_id=user_id,
        k=k,
        filter_seen=filter_seen,
    )
    explanations = [explain_item(artifacts, item_id, max_features) for item_id, _ in recs]
    return recs, explanations


def resolve_user_ids(
    artifacts: RecoArtifacts, user_ids: Iterable[int], k: int
) -> dict[int, list[tuple[int, float]]]:
    results: dict[int, list[tuple[int, float]]] = {}
    for uid in user_ids:
        results[uid] = recommend_for_user(artifacts, uid, k)
    return results
