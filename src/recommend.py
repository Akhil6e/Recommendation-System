"""Unified recommend(user_id, k, model) entry point.

Cold-start routing rule (CLAUDE.md Section 10): if a user is unknown (not
seen during training) or in the low-interaction cold-start bucket, serve
the PopularityRecommender regardless of the requested model; otherwise
serve the requested model (SVD or GRU).

Note: on stock MovieLens 100k the low-interaction bucket is empty by
construction (every user has >= 20 ratings; see src/data/preprocess.py
docstring), so in practice this rule is exercised via *unknown* user_ids
-- exactly the cold-start case that matters at serving time.

This module loads all artifacts once and is meant to be imported by both
the FastAPI service (app/api.py) and the Streamlit app (app/streamlit_app.py)
so there is a single source of truth for the routing logic.

Serving reads exclusively from artifacts/ (gru_model.pt, id_maps.pkl,
serving_bundle.pkl) -- not data/raw or data/processed -- so this module
works unmodified inside the Docker image, which never copies data/ in
(see Dockerfile / .dockerignore, CLAUDE.md Section 19). The bundle is
produced once by `python -m src.data.preprocess`
(src/data/preprocess.py:build_and_save_serving_bundle).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import List, Literal, Optional

import torch

from src.config import Config, load_config
from src.data.preprocess import pad_sequence
from src.models.baseline_svd import SVDBaseline, train_svd_baseline
from src.models.gru_model import GRURecommender
from src.models.popularity import PopularityRecommender

ModelName = Literal["gru", "svd", "popularity"]


@dataclass
class Recommendation:
    item_id: int
    title: str
    score: float


class RecommenderService:
    """Loads all trained artifacts once and serves recommend() calls for
    any of the three models, applying the cold-start routing rule."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or load_config()

        bundle_path = self.config.path(self.config.artifacts.id_maps_path).parent / "serving_bundle.pkl"
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"{bundle_path} not found. Run `python -m src.data.preprocess` first -- "
                "it builds this self-contained serving bundle alongside the training data."
            )
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)

        self.id_maps = bundle["id_maps"]
        self.item_popularity = bundle["item_popularity"]
        self.svd_train_df = bundle["svd_train_df"]
        self.item_titles = bundle["item_titles"]
        self.user_history = bundle["user_history"]

        # A user is served by fallback if unknown to the id maps, or below
        # the low-interaction cold-start threshold used at preprocessing time.
        self.cold_start_user_ids = self.id_maps["cold_start_user_ids"]

        # --- Popularity (always available; the cold-start fallback) ---
        self.popularity = PopularityRecommender().fit_from_counts(self.item_popularity)

        # --- SVD (trained fresh from the bundled train split; fast, ~2s) ---
        self.svd: SVDBaseline = train_svd_baseline(self.config, train_df=self.svd_train_df)

        # --- GRU (loaded from artifacts/gru_model.pt if it exists) ---
        self.gru: Optional[GRURecommender] = None
        model_path = self.config.path(self.config.artifacts.model_path)
        if model_path.exists():
            gru_cfg = self.config.gru
            self.gru = GRURecommender(
                num_items=self.id_maps["num_items"],
                embed_dim=gru_cfg.embed_dim,
                hidden_dim=gru_cfg.hidden_dim,
                num_layers=gru_cfg.num_layers,
                dropout=gru_cfg.dropout,
                use_attention=gru_cfg.use_attention,
            )
            self.gru.load_state_dict(torch.load(model_path, map_location="cpu"))
            self.gru.eval()
        else:
            print(f"[recommend] Warning: no GRU checkpoint at {model_path}; "
                  "gru recommendations will fall back to popularity.")

    def is_cold_start(self, user_id: int) -> bool:
        return (
            user_id not in self.id_maps["user_id_to_idx"]
            or user_id in self.cold_start_user_ids
        )

    def _titled(self, item_score_pairs: List[tuple]) -> List[Recommendation]:
        return [
            Recommendation(item_id=iid, title=self.item_titles.get(iid, "Unknown title"), score=float(score))
            for iid, score in item_score_pairs
        ]

    def _popularity_recs(self, user_id: int, k: int) -> List[Recommendation]:
        seen = set(self.user_history.get(user_id, []))
        ranked = self.popularity._ranked_items
        # score = raw popularity count, for display purposes
        result = [(iid, self.item_popularity.get(iid, 0)) for iid in ranked if iid not in seen][:k]
        return self._titled(result)

    def _svd_recs(self, user_id: int, k: int) -> List[Recommendation]:
        return self._titled(self.svd.recommend(user_id, k))

    def _gru_recs(self, user_id: int, k: int) -> List[Recommendation]:
        if self.gru is None:
            return self._popularity_recs(user_id, k)

        history = self.user_history.get(user_id, [])
        item_id_to_idx = self.id_maps["item_id_to_idx"]
        history_idx = [item_id_to_idx[iid] for iid in history if iid in item_id_to_idx]
        seq = pad_sequence(history_idx, self.id_maps["max_seq_len"])

        seq_t = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits = self.gru(seq_t).squeeze(0)
        logits = logits.clone()
        logits[0] = float("-inf")
        for item_idx in set(history_idx):
            logits[item_idx] = float("-inf")

        top_k = torch.topk(logits, k=min(k, logits.shape[0]))
        idx_to_item_id = self.id_maps["idx_to_item_id"]
        result = [
            (idx_to_item_id[idx], score)
            for idx, score in zip(top_k.indices.tolist(), top_k.values.tolist())
        ]
        return self._titled(result)

    def recommend(self, user_id: int, k: int, model: ModelName = "gru") -> dict:
        """Top-level entry point used by both the API and the Streamlit app.

        Returns a dict: {user_id, model, cold_start, recommendations: [Recommendation, ...]}
        """
        cold_start = self.is_cold_start(user_id)
        if cold_start:
            recs = self._popularity_recs(user_id, k)
            served_model = "popularity"
        elif model == "svd":
            recs = self._svd_recs(user_id, k)
            served_model = "svd"
        elif model == "popularity":
            recs = self._popularity_recs(user_id, k)
            served_model = "popularity"
        else:  # "gru" (default)
            recs = self._gru_recs(user_id, k)
            served_model = "gru"

        return {
            "user_id": user_id,
            "model": served_model,
            "cold_start": cold_start,
            "recommendations": recs,
        }

    def get_user_history(self, user_id: int, limit: int = 10) -> List[dict]:
        """Recent interaction history for display (Streamlit), most recent first."""
        history = self.user_history.get(user_id, [])
        recent = list(reversed(history))[:limit]
        return [{"item_id": iid, "title": self.item_titles.get(iid, "Unknown title")} for iid in recent]

    def known_user_ids(self) -> List[int]:
        return sorted(self.id_maps["user_id_to_idx"].keys())


if __name__ == "__main__":
    service = RecommenderService()
    uid = service.known_user_ids()[0]
    for m in ["gru", "svd", "popularity"]:
        result = service.recommend(uid, k=5, model=m)
        print(f"\n[{m}] user {uid} cold_start={result['cold_start']}")
        for r in result["recommendations"]:
            print(f"  {r.item_id}: {r.title} (score={r.score:.3f})")

    unknown_uid = max(service.known_user_ids()) + 1000
    result = service.recommend(unknown_uid, k=5, model="gru")
    print(f"\n[cold-start test] unknown user {unknown_uid}: cold_start={result['cold_start']}, model={result['model']}")
