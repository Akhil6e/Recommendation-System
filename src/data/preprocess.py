"""Builds id maps, cold-start buckets, and leave-one-out sequence splits.

Pipeline (see CLAUDE.md Section 8.4):
  1. Contiguous integer id maps for users and items. Item index 0 is
     reserved as the padding token; real items start at 1.
  2. Users with fewer than `min_interactions_per_user` interactions are
     bucketed as cold-start: excluded from GRU training/eval, served by
     the popularity fallback instead (src/models/popularity.py).
  3. Remaining ("eligible") users' interactions are sorted by timestamp
     ascending per user, producing a per-user item-index sequence.
  4. Leave-one-out split per eligible user:
       test  = last item
       val   = second-to-last item
       train = everything before that
  5. Sliding-window (input_prefix -> next_item) training pairs are
     generated from each user's train sequence -- this gives more
     training signal than a single whole-sequence example per user,
     which matters on a dataset as small as ml-100k.
  6. Every input sequence is left-padded/truncated to `max_seq_len` so
     the most recent items sit at the end (the GRU's final hidden state
     is then a recency-weighted summary).

Note on ml-100k specifically: the released dataset is pre-filtered so
every user already has >= 20 ratings. With the default
min_interactions_per_user=5 the cold-start bucket is therefore empty by
construction -- there's no way to demonstrate "too few interactions"
cold start on stock ml-100k. Cold start is instead exercised the way it
matters in production: an unrecognized/unknown user_id at serving time
(see src/recommend.py and app/api.py), which the low-interaction bucket
would also route to popularity if it were ever non-empty.

Also produces the raw (user_id, item_id, rating) training split in the
format `surprise` expects for the SVD baseline: it trains on the same
information cutoff (held-out val/test items excluded for eligible
users) but, unlike the GRU, is not restricted to eligible users -- it
can use cold-start users' full history too, since collaborative
filtering doesn't require a minimum sequence length. That asymmetry is
realistic (it's precisely SVD's advantage on sparse users) and both
models are still scored on the identical held-out test items for the
identical eligible users, which is what makes the comparison fair.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.load import load_all


def pad_sequence(seq: List[int], max_len: int) -> np.ndarray:
    """Left-pad with 0 (padding token) or truncate to the most recent max_len items."""
    if len(seq) >= max_len:
        return np.array(seq[-max_len:], dtype=np.int64)
    padded = [0] * (max_len - len(seq)) + list(seq)
    return np.array(padded, dtype=np.int64)


def build_id_maps(ratings: pd.DataFrame) -> Tuple[dict, dict, dict, dict]:
    """Build contiguous 0-indexed user maps and 1-indexed item maps (0 = padding)."""
    user_ids = sorted(ratings["user_id"].unique())
    item_ids = sorted(ratings["item_id"].unique())

    user_id_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
    idx_to_user_id = {idx: uid for uid, idx in user_id_to_idx.items()}

    item_id_to_idx = {iid: idx + 1 for idx, iid in enumerate(item_ids)}  # +1: reserve 0
    idx_to_item_id = {idx: iid for iid, idx in item_id_to_idx.items()}

    return user_id_to_idx, idx_to_user_id, item_id_to_idx, idx_to_item_id


def build_dataset(config: Config) -> dict:
    """Run the full preprocessing pipeline and return everything needed downstream."""
    ratings, _items = load_all(config)
    max_seq_len = config.data.max_seq_len
    min_interactions = config.data.min_interactions_per_user

    user_id_to_idx, idx_to_user_id, item_id_to_idx, idx_to_item_id = build_id_maps(ratings)
    ratings = ratings.copy()
    ratings["user_idx"] = ratings["user_id"].map(user_id_to_idx)
    ratings["item_idx"] = ratings["item_id"].map(item_id_to_idx)

    interactions_per_user = ratings.groupby("user_id").size()
    cold_start_user_ids = set(
        interactions_per_user[interactions_per_user < min_interactions].index
    )
    eligible_user_ids = set(user_id_to_idx.keys()) - cold_start_user_ids

    train_X: List[np.ndarray] = []
    train_y: List[int] = []
    val_input_seqs: Dict[int, np.ndarray] = {}
    val_relevant: Dict[int, set] = {}
    test_input_seqs: Dict[int, np.ndarray] = {}
    test_relevant: Dict[int, set] = {}

    # Rows to exclude from the SVD training split: each eligible user's
    # held-out val + test interactions (same information cutoff as GRU).
    held_out_rows = set()

    grouped = ratings.sort_values("timestamp").groupby("user_id")
    for user_id, group in grouped:
        user_idx = user_id_to_idx[user_id]
        if user_id in cold_start_user_ids:
            continue  # excluded from GRU training/eval entirely

        seq = group["item_idx"].tolist()
        row_indices = group.index.tolist()
        L = len(seq)
        # min_interactions_per_user >= 3 guarantees a non-empty train_seq;
        # the shipped config uses 5, and ml-100k guarantees >= 20 anyway.
        test_item = seq[-1]
        val_item = seq[-2]
        train_seq = seq[:-2]

        held_out_rows.add(row_indices[-1])  # test row
        held_out_rows.add(row_indices[-2])  # val row

        # Sliding-window training pairs: input_prefix -> next_item.
        for t in range(1, len(train_seq)):
            input_prefix = train_seq[:t]
            target = train_seq[t]
            train_X.append(pad_sequence(input_prefix, max_seq_len))
            train_y.append(target)

        # Validation: context = train_seq only, relevant = {val_item}.
        val_input_seqs[user_idx] = pad_sequence(train_seq, max_seq_len)
        val_relevant[user_idx] = {val_item}

        # Test: context = train_seq + val_item, relevant = {test_item}.
        test_input_seqs[user_idx] = pad_sequence(train_seq + [val_item], max_seq_len)
        test_relevant[user_idx] = {test_item}

    train_X_arr = np.stack(train_X) if train_X else np.zeros((0, max_seq_len), dtype=np.int64)
    train_y_arr = np.array(train_y, dtype=np.int64)

    svd_train_df = ratings.loc[~ratings.index.isin(held_out_rows), ["user_id", "item_id", "rating"]].reset_index(drop=True)

    # Item popularity from the same leakage-safe train interactions
    # (used by the popularity cold-start fallback).
    item_popularity = svd_train_df["item_id"].value_counts().to_dict()

    id_maps = {
        "user_id_to_idx": user_id_to_idx,
        "idx_to_user_id": idx_to_user_id,
        "item_id_to_idx": item_id_to_idx,
        "idx_to_item_id": idx_to_item_id,
        "num_users": len(user_id_to_idx),
        "num_items": len(item_id_to_idx),
        "cold_start_user_ids": cold_start_user_ids,
        "eligible_user_ids": eligible_user_ids,
        "min_interactions_per_user": min_interactions,
        "max_seq_len": max_seq_len,
    }

    return {
        "id_maps": id_maps,
        "train_X": train_X_arr,
        "train_y": train_y_arr,
        "val_input_seqs": val_input_seqs,
        "val_relevant": val_relevant,
        "test_input_seqs": test_input_seqs,
        "test_relevant": test_relevant,
        "svd_train_df": svd_train_df,
        "item_popularity": item_popularity,
    }


def save_dataset(dataset: dict, config: Config) -> None:
    processed_dir = config.path(config.data.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = config.path(config.artifacts.id_maps_path).parent
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        processed_dir / "train_pairs.npz",
        X=dataset["train_X"],
        y=dataset["train_y"],
    )
    with open(processed_dir / "val.pkl", "wb") as f:
        pickle.dump(
            {"input_seqs": dataset["val_input_seqs"], "relevant": dataset["val_relevant"]}, f
        )
    with open(processed_dir / "test.pkl", "wb") as f:
        pickle.dump(
            {"input_seqs": dataset["test_input_seqs"], "relevant": dataset["test_relevant"]}, f
        )
    dataset["svd_train_df"].to_csv(processed_dir / "svd_train.csv", index=False)
    with open(processed_dir / "item_popularity.pkl", "wb") as f:
        pickle.dump(dataset["item_popularity"], f)

    with open(config.path(config.artifacts.id_maps_path), "wb") as f:
        pickle.dump(dataset["id_maps"], f)

    meta = {
        "num_users": dataset["id_maps"]["num_users"],
        "num_items": dataset["id_maps"]["num_items"],
        "num_cold_start_users": len(dataset["id_maps"]["cold_start_user_ids"]),
        "num_eligible_users": len(dataset["id_maps"]["eligible_user_ids"]),
        "num_train_pairs": int(dataset["train_X"].shape[0]),
        "num_svd_train_rows": int(len(dataset["svd_train_df"])),
    }
    with open(processed_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("[preprocess] Saved processed dataset:")
    for k, v in meta.items():
        print(f"  {k}: {v}")


def build_and_save_serving_bundle(dataset: dict, config: Config) -> None:
    """Bundle everything the *serving* path (src/recommend.py, used by
    app/api.py and app/streamlit_app.py) needs into a single self-contained
    artifacts/serving_bundle.pkl.

    This decouples serving from data/raw and data/processed entirely, which
    matters for Docker: the Dockerfile (Section 19) only copies source +
    artifacts/, not the (gitignored, potentially large) data/ directory. All
    of the pieces below -- item titles, popularity counts, per-user history,
    and the SVD training split -- are cheap to bundle at preprocessing time.
    """
    from src.data.load import load_items, load_ratings

    raw_dir = config.path(config.data.raw_dir)
    items_df = load_items(raw_dir)
    item_titles = dict(zip(items_df["item_id"], items_df["title"]))

    ratings = load_ratings(raw_dir)
    user_history = (
        ratings.sort_values("timestamp").groupby("user_id")["item_id"].apply(list).to_dict()
    )

    bundle = {
        "id_maps": dataset["id_maps"],
        "item_popularity": dataset["item_popularity"],
        "svd_train_df": dataset["svd_train_df"],
        "item_titles": item_titles,
        "user_history": user_history,
    }

    bundle_path = config.path(config.artifacts.id_maps_path).parent / "serving_bundle.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[preprocess] Saved self-contained serving bundle to {bundle_path}")


def load_processed(config: Config) -> dict:
    """Load everything saved by save_dataset() back into memory."""
    processed_dir = config.path(config.data.processed_dir)

    with np.load(processed_dir / "train_pairs.npz") as npz:
        train_X, train_y = npz["X"], npz["y"]
    with open(processed_dir / "val.pkl", "rb") as f:
        val = pickle.load(f)
    with open(processed_dir / "test.pkl", "rb") as f:
        test = pickle.load(f)
    with open(processed_dir / "item_popularity.pkl", "rb") as f:
        item_popularity = pickle.load(f)
    svd_train_df = pd.read_csv(processed_dir / "svd_train.csv")
    with open(config.path(config.artifacts.id_maps_path), "rb") as f:
        id_maps = pickle.load(f)

    return {
        "id_maps": id_maps,
        "train_X": train_X,
        "train_y": train_y,
        "val_input_seqs": val["input_seqs"],
        "val_relevant": val["relevant"],
        "test_input_seqs": test["input_seqs"],
        "test_relevant": test["relevant"],
        "svd_train_df": svd_train_df,
        "item_popularity": item_popularity,
    }


def main(config: Config | None = None) -> None:
    config = config or load_config()
    from src.config import set_all_seeds

    set_all_seeds(config.seed)
    dataset = build_dataset(config)
    save_dataset(dataset, config)
    build_and_save_serving_bundle(dataset, config)


if __name__ == "__main__":
    main()
