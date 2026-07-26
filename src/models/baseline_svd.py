"""Classical collaborative-filtering baseline: biased matrix factorization
(SVD) via scikit-surprise, trained on explicit ratings.

This is the "order-agnostic" baseline the whole project's narrative
contrasts against the GRU sequential model: SVD sees the full bag of a
user's rated items with no notion of order or recency.
"""
from __future__ import annotations

from typing import List

import pandas as pd
from surprise import SVD, Dataset, Reader

from src.config import Config, load_config


class SVDBaseline:
    """Wraps surprise's SVD for top-N recommendation generation."""

    def __init__(self, n_factors: int, n_epochs: int, lr_all: float, reg_all: float, seed: int):
        self.model = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            random_state=seed,
        )
        self._user_seen: dict[int, set[int]] = {}
        self._all_item_ids: List[int] = []
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "SVDBaseline":
        """Fit on a raw (user_id, item_id, rating) DataFrame."""
        reader = Reader(rating_scale=(train_df["rating"].min(), train_df["rating"].max()))
        data = Dataset.load_from_df(train_df[["user_id", "item_id", "rating"]], reader)
        trainset = data.build_full_trainset()
        self.model.fit(trainset)

        self._all_item_ids = sorted(train_df["item_id"].unique().tolist())
        self._user_seen = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
        self._fitted = True
        return self

    def recommend(self, user_id: int, k: int, exclude_seen: bool = True) -> List[tuple[int, float]]:
        """Return top-k (item_id, predicted_rating) for a user, ranked descending."""
        if not self._fitted:
            raise RuntimeError("Call fit() before recommend().")

        seen = self._user_seen.get(user_id, set()) if exclude_seen else set()
        candidates = [iid for iid in self._all_item_ids if iid not in seen]

        scored = [(iid, self.model.predict(user_id, iid).est) for iid in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def recommend_ids(self, user_id: int, k: int, exclude_seen: bool = True) -> List[int]:
        """Convenience wrapper returning just the ranked item ids (for the eval harness)."""
        return [iid for iid, _ in self.recommend(user_id, k, exclude_seen)]


def train_svd_baseline(config: Config | None = None, train_df: pd.DataFrame | None = None) -> SVDBaseline:
    """Train SVD on `train_df` if given, else load it via
    src.data.preprocess.load_processed (offline/training-time path, needs
    data/processed). The serving path (src/recommend.py) passes train_df
    explicitly from its self-contained artifacts bundle instead."""
    config = config or load_config()
    if train_df is None:
        from src.data.preprocess import load_processed

        train_df = load_processed(config)["svd_train_df"]

    model = SVDBaseline(
        n_factors=config.svd.n_factors,
        n_epochs=config.svd.n_epochs,
        lr_all=config.svd.lr_all,
        reg_all=config.svd.reg_all,
        seed=config.seed,
    )
    print(f"[svd] Training SVD on {len(train_df)} ratings "
          f"({train_df['user_id'].nunique()} users, {train_df['item_id'].nunique()} items)...")
    model.fit(train_df)
    print("[svd] Training complete.")
    return model


if __name__ == "__main__":
    cfg = load_config()
    from src.config import set_all_seeds

    set_all_seeds(cfg.seed)
    svd = train_svd_baseline(cfg)
    sample_user = svd._all_item_ids and next(iter(svd._user_seen))
    print(f"[svd] Sample top-5 for user {sample_user}: {svd.recommend(sample_user, 5)}")
