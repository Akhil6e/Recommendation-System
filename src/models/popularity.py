"""Popularity fallback: the cold-start recommender.

Recommends the globally most-interacted items, filtering out anything
the requesting user has already seen. Used for (a) users below
min_interactions_per_user, and (b) unrecognized user_ids at serving
time -- see src/recommend.py for the routing rule.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Optional


class PopularityRecommender:
    def __init__(self):
        self._ranked_items: List[int] = []
        self._fitted = False

    def fit(self, train_interactions: Iterable[tuple]) -> "PopularityRecommender":
        """train_interactions: iterable of (user_id, item_id[, ...]) tuples,
        or anything where each element's second position is an item_id."""
        counts: Counter = Counter()
        for row in train_interactions:
            counts[row[1]] += 1
        self._ranked_items = [item for item, _ in counts.most_common()]
        self._fitted = True
        return self

    def fit_from_counts(self, item_counts: dict) -> "PopularityRecommender":
        """Fit directly from a precomputed {item_id: count} dict."""
        self._ranked_items = [
            item for item, _ in sorted(item_counts.items(), key=lambda x: x[1], reverse=True)
        ]
        self._fitted = True
        return self

    def recommend(self, user_id, k: int, exclude_seen: Optional[set] = None) -> List[int]:
        if not self._fitted:
            raise RuntimeError("Call fit() or fit_from_counts() before recommend().")
        exclude_seen = exclude_seen or set()
        result = [item for item in self._ranked_items if item not in exclude_seen]
        return result[:k]
