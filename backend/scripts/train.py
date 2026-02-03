import argparse
import json
import os
import pickle
from collections import defaultdict
from math import log
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from lightfm import LightFM
from lightfm.data import Dataset
from lightfm.evaluation import auc_score, precision_at_k, recall_at_k, reciprocal_rank
from scipy.sparse import coo_matrix


EVENT_WEIGHT = {
    "view": 1.0,
    "addtocart": 3.0,
    "transaction": 6.0,
}


def limit_top(df: pd.DataFrame, column: str, max_items: Optional[int]) -> pd.DataFrame:
    if not max_items:
        return df
    top = df[column].value_counts().head(max_items).index
    return df[df[column].isin(top)].copy()


def load_events(events_path: str, max_events: Optional[int]) -> pd.DataFrame:
    events = pd.read_csv(events_path, usecols=["visitorid", "itemid", "event"])
    events = events[events["event"].isin(EVENT_WEIGHT.keys())].copy()
    if max_events:
        events = events.sample(n=max_events, random_state=42)
    events["weight"] = events["event"].map(EVENT_WEIGHT).astype("float32")
    return events


def load_category_tree(categories_path: str) -> Dict[str, Optional[str]]:
    categories = pd.read_csv(categories_path, usecols=["categoryid", "parentid"])
    parent_map: Dict[str, Optional[str]] = {}
    for row in categories.itertuples(index=False):
        cat = str(row.categoryid)
        parent = None if pd.isna(row.parentid) else str(int(row.parentid))
        parent_map[cat] = parent
    return parent_map


def category_ancestors(
    category: str,
    parent_map: Dict[str, Optional[str]],
    cache: Dict[str, List[str]],
    max_depth: int = 10,
) -> List[str]:
    if category in cache:
        return cache[category]

    ancestors: List[str] = []
    current = category
    depth = 0
    while current in parent_map and parent_map[current] is not None and depth < max_depth:
        parent = parent_map[current]
        if parent is None:
            break
        ancestors.append(parent)
        current = parent
        depth += 1

    cache[category] = ancestors
    return ancestors


def build_item_features(
    properties_path: str,
    parent_map: Dict[str, Optional[str]],
    item_ids: set[int],
) -> Dict[int, List[str]]:
    props = pd.read_csv(
        properties_path,
        usecols=["itemid", "property", "value"],
        dtype={"itemid": "int64", "property": "string", "value": "string"},
        low_memory=False,
    )
    props = props[props["itemid"].isin(item_ids)].drop_duplicates()

    features_map: Dict[int, set[str]] = defaultdict(set)
    ancestor_cache: Dict[str, List[str]] = {}

    for row in props.itertuples(index=False):
        item_id = int(row.itemid)
        prop = str(row.property)
        val = str(row.value)
        features_map[item_id].add(f"{prop}={val}")
        if prop == "categoryid":
            features_map[item_id].add(f"category:{val}")
            for anc in category_ancestors(val, parent_map, ancestor_cache):
                features_map[item_id].add(f"category_ancestor:{anc}")

    return {item_id: sorted(list(features)) for item_id, features in features_map.items()}


def compute_feature_idf(item_features_map: Dict[int, List[str]]) -> Dict[str, float]:
    feature_counts: Dict[str, int] = defaultdict(int)
    for features in item_features_map.values():
        for feat in features:
            feature_counts[feat] += 1

    total_items = max(len(item_features_map), 1)
    idf_scores: Dict[str, float] = {}
    for feat, count in feature_counts.items():
        idf_scores[feat] = log(1 + total_items / (1 + count))

    return idf_scores


def build_dataset(
    events: pd.DataFrame,
    item_features_map: Dict[int, List[str]],
):
    user_ids = events["visitorid"].astype("int64").unique().tolist()
    item_ids = events["itemid"].astype("int64").unique().tolist()

    all_features = sorted(
        {feat for feats in item_features_map.values() for feat in feats}
    )

    dataset = Dataset()
    dataset.fit(user_ids, item_ids, item_features=all_features)

    interactions, weights = dataset.build_interactions(
        (
            int(row.visitorid),
            int(row.itemid),
            float(row.weight),
        )
        for row in events.itertuples(index=False)
    )

    item_features = dataset.build_item_features(
        (
            int(item_id),
            item_features_map.get(int(item_id), []),
        )
        for item_id in item_ids
    )

    return dataset, interactions.tocsr(), weights.tocsr(), item_features.tocsr()


def train_test_split(
    interactions: coo_matrix,
    weights: Optional[coo_matrix],
    test_percentage: float,
    random_state: int,
):
    interactions = interactions.tocoo()
    weights = weights.tocoo() if weights is not None else None

    rng = np.random.RandomState(random_state)
    mask = rng.rand(interactions.nnz) < test_percentage

    def build(coo: coo_matrix, keep_mask: np.ndarray):
        return coo_matrix(
            (coo.data[keep_mask], (coo.row[keep_mask], coo.col[keep_mask])),
            shape=coo.shape,
        ).tocsr()

    train_inter = build(interactions, ~mask)
    test_inter = build(interactions, mask)

    if weights is not None:
        train_w = build(weights, ~mask)
        test_w = build(weights, mask)
    else:
        train_w = None
        test_w = None

    return train_inter, test_inter, train_w, test_w


def train_model(
    interactions: coo_matrix,
    weights: coo_matrix,
    item_features: coo_matrix,
    epochs: int,
    threads: int,
    components: int,
    loss: str,
    learning_rate: float,
    user_alpha: float,
    item_alpha: float,
    seed: int,
    eval_k: int,
):
    train, test, train_w, _ = train_test_split(
        interactions, weights, test_percentage=0.2, random_state=seed
    )
    model = LightFM(
        loss=loss,
        no_components=components,
        learning_rate=learning_rate,
        user_alpha=user_alpha,
        item_alpha=item_alpha,
        random_state=seed,
    )
    if train_w is not None:
        train_w = train_w.tocoo()
    for epoch in range(epochs):
        model.fit_partial(
            train,
            sample_weight=train_w,
            item_features=item_features,
            epochs=1,
            num_threads=threads,
        )
        print(f"Epoch {epoch + 1}/{epochs} done")

    prec = float(
        np.nanmean(
            precision_at_k(model, test, k=eval_k, item_features=item_features)
        )
    )
    rec = float(
        np.nanmean(recall_at_k(model, test, k=eval_k, item_features=item_features))
    )
    auc = float(np.nanmean(auc_score(model, test, item_features=item_features)))
    mrr = float(
        np.nanmean(reciprocal_rank(model, test, item_features=item_features))
    )

    metrics = {
        f"precision_at_{eval_k}": prec,
        f"recall_at_{eval_k}": rec,
        "auc": auc,
        "mrr": mrr,
    }

    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--events",
        required=True,
        help="Path to RetailRocket events.csv",
    )
    parser.add_argument(
        "--properties",
        required=True,
        help="Path to RetailRocket item_properties.csv",
    )
    parser.add_argument(
        "--categories",
        required=True,
        help="Path to RetailRocket category_tree.csv",
    )
    parser.add_argument("--out", default="./artifacts")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--components", type=int, default=64)
    parser.add_argument("--loss", default="warp", choices=["warp", "bpr", "warp-kos"])
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--user-alpha", type=float, default=0.0)
    parser.add_argument("--item-alpha", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-k", type=int, default=10)
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument(
        "--metrics-out",
        default=None,
        help="Optional path to write metrics JSON (e.g. ../metrics/latest.json)",
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    events = load_events(args.events, args.max_events)
    events = limit_top(events, "visitorid", args.max_users)
    events = limit_top(events, "itemid", args.max_items)

    item_ids = set(events["itemid"].astype("int64").unique().tolist())
    parent_map = load_category_tree(args.categories)
    item_features_map = build_item_features(args.properties, parent_map, item_ids)

    dataset, interactions, weights, item_features = build_dataset(
        events, item_features_map
    )

    model, metrics = train_model(
        interactions,
        weights,
        item_features,
        args.epochs,
        args.threads,
        args.components,
        args.loss,
        args.learning_rate,
        args.user_alpha,
        args.item_alpha,
        args.seed,
        args.evaluation_k,
    )

    user_id_map, _, item_id_map, _ = dataset.mapping()
    item_id_list = [
        item_id for item_id, _idx in sorted(item_id_map.items(), key=lambda x: x[1])
    ]
    if weights is not None:
        item_popularity = np.asarray(weights.sum(axis=0)).ravel()
    else:
        item_popularity = np.asarray(interactions.sum(axis=0)).ravel()

    artifacts = {
        "model": model,
        "user_id_map": user_id_map,
        "item_id_map": item_id_map,
        "item_id_list": [int(x) for x in item_id_list],
        "item_popularity": item_popularity,
        "user_items": interactions.tocsr(),
        "item_features": item_features.tocsr(),
        "item_features_map": item_features_map,
        "feature_idf": compute_feature_idf(item_features_map),
    }

    with open(os.path.join(args.out, "artifacts.pkl"), "wb") as f:
        pickle.dump(artifacts, f)

    metrics["n_users"] = len(user_id_map)
    metrics["n_items"] = len(item_id_map)
    metrics["n_interactions"] = int(interactions.nnz)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    if args.metrics_out:
        metrics_dir = os.path.dirname(args.metrics_out)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        with open(args.metrics_out, "w") as f:
            json.dump(metrics, f, indent=2)

    print("Saved artifacts to", args.out)
    print("Metrics", metrics)


if __name__ == "__main__":
    main()
