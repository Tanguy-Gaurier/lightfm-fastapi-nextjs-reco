import argparse
import os
import zipfile
from typing import List, Optional

import pandas as pd


EVENTS_KEEP = {"view", "addtocart", "transaction"}


def extract_zip(zip_path: str, out_dir: str) -> str:
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return raw_dir


def prepare_events(events_path: str, out_dir: str, max_events: Optional[int]) -> str:
    events = pd.read_csv(events_path, usecols=["visitorid", "itemid", "event"])
    events = events[events["event"].isin(EVENTS_KEEP)].copy()
    if max_events:
        events = events.sample(n=max_events, random_state=42)
    events_path_out = os.path.join(out_dir, "events_prepared.csv")
    events.to_csv(events_path_out, index=False)
    return events_path_out


def prepare_item_properties(
    props_paths: List[str],
    out_dir: str,
    item_ids: set[int],
) -> str:
    out_path = os.path.join(out_dir, "item_properties_prepared.csv")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)

    header_written = False
    for props_path in props_paths:
        for chunk in pd.read_csv(
            props_path,
            usecols=["itemid", "property", "value"],
            dtype={"itemid": "string", "property": "string", "value": "string"},
            chunksize=1_000_000,
            low_memory=False,
        ):
            chunk["itemid"] = pd.to_numeric(chunk["itemid"], errors="coerce")
            chunk = chunk.dropna(subset=["itemid"])
            chunk["itemid"] = chunk["itemid"].astype("int64")
            chunk = chunk[chunk["itemid"].isin(item_ids)]
            chunk = chunk.drop_duplicates()
            if chunk.empty:
                continue
            chunk.to_csv(out_path, index=False, mode="a", header=not header_written)
            header_written = True

    if not header_written:
        pd.DataFrame(columns=["itemid", "property", "value"]).to_csv(
            out_path, index=False
        )

    return out_path


def copy_category_tree(cat_path: str, out_dir: str) -> str:
    out_path = os.path.join(out_dir, "category_tree_prepared.csv")
    pd.read_csv(cat_path, usecols=["categoryid", "parentid"]).to_csv(
        out_path, index=False
    )
    return out_path


def resolve_raw_dir(
    zip_path: Optional[str], raw_dir: Optional[str], out_dir: str
) -> str:
    if zip_path:
        return extract_zip(zip_path, out_dir)
    if raw_dir:
        return os.path.abspath(raw_dir)
    raise ValueError("Provide either --zip or --raw-dir")


def find_property_files(raw_dir: str) -> List[str]:
    full_path = os.path.join(raw_dir, "item_properties.csv")
    if os.path.exists(full_path):
        return [full_path]

    part1 = os.path.join(raw_dir, "item_properties_part1.csv")
    part2 = os.path.join(raw_dir, "item_properties_part2.csv")
    if os.path.exists(part1) and os.path.exists(part2):
        return [part1, part2]

    raise FileNotFoundError("item_properties.csv or item_properties_part1/2.csv not found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", help="Path to Kaggle zip file")
    parser.add_argument("--raw-dir", help="Path to extracted dataset folder")
    parser.add_argument("--out", default="./data")
    parser.add_argument("--max-events", type=int, default=None)
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    raw_dir = resolve_raw_dir(args.zip, args.raw_dir, out_dir)

    events_path = os.path.join(raw_dir, "events.csv")
    cat_path = os.path.join(raw_dir, "category_tree.csv")

    if not os.path.exists(events_path):
        raise FileNotFoundError("events.csv not found in zip")
    if not os.path.exists(cat_path):
        raise FileNotFoundError("category_tree.csv not found in zip")

    props_paths = find_property_files(raw_dir)

    events_prepared = prepare_events(events_path, out_dir, args.max_events)
    events_df = pd.read_csv(events_prepared, usecols=["itemid"])
    item_ids = set(events_df["itemid"].astype("int64").unique().tolist())

    props_prepared = prepare_item_properties(props_paths, out_dir, item_ids)
    cat_prepared = copy_category_tree(cat_path, out_dir)

    print("Prepared:")
    print("-", events_prepared)
    print("-", props_prepared)
    print("-", cat_prepared)


if __name__ == "__main__":
    main()
