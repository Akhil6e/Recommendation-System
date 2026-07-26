"""Ranking-evaluation harness for the recommendation models.

This module is the backbone of the whole project: SVD and GRU are both
scored through the *same* functions on the *same* held-out data, so the
comparison in artifacts/results.json is fair. Kept NumPy-pure (no torch
import) so it's trivially unit-testable in isolation -- see
tests/test_metrics.py.

Honesty note (see README): under leave-one-out evaluation there is
exactly one held-out relevant item per user for the sequential model, so
recall@k == hit_rate@k and precision@k == hit_rate@k / k in that setting.
HR@k, NDCG@k, and MRR are therefore the meaningful headline metrics for
the sequential task; precision/recall are reported mainly for the SVD
baseline's top-N framing and for completeness.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Set


def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of the top-k recommendations that are relevant."""
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Fraction of relevant items captured in the top-k."""
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def hit_rate_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """1.0 if at least one relevant item is in the top-k, else 0.0."""
    top_k = recommended[:k]
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def _dcg_at_k(rels: List[int], k: int) -> float:
    """DCG of a binary relevance sequence (1 = relevant, 0 = not)."""
    dcg = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        if rel:
            dcg += rel / math.log2(i + 1)
    return dcg


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k.

    DCG = sum over i in [1..k] of rel_i / log2(i + 1), where rel_i = 1 if
    recommended[i-1] is relevant else 0. IDCG is the DCG of the ideal
    ranking (all relevant items first). Returns DCG / IDCG, or 0.0 if
    IDCG is 0 (no relevant items to rank at all).
    """
    if k <= 0 or not relevant:
        return 0.0
    top_k = recommended[:k]
    rels = [1 if item in relevant else 0 for item in top_k]
    dcg = _dcg_at_k(rels, k)

    ideal_hits = min(len(relevant), k)
    ideal_rels = [1] * ideal_hits
    idcg = _dcg_at_k(ideal_rels, k)

    return dcg / idcg if idcg > 0 else 0.0


def mrr(recommended: List[int], relevant: Set[int]) -> float:
    """Mean Reciprocal Rank contribution for one user.

    1 / (rank of the first relevant item, 1-indexed), or 0.0 if no
    relevant item appears anywhere in `recommended`. Caller averages
    this across users to get the corpus-level MRR.
    """
    for i, item in enumerate(recommended, start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def evaluate_model(
    recommend_fn: Callable[[int], List[int]],
    test_dict: Dict[int, Set[int]],
    k_values: Iterable[int],
) -> dict:
    """Evaluate a recommender across all users in test_dict.

    Args:
        recommend_fn: callable mapping user_id -> ranked list of item ids
            (already excludes items the user has already seen).
        test_dict: user_id -> set of relevant (held-out) item ids.
        k_values: the cutoffs to report precision/recall/ndcg/hr at.

    Returns:
        A flat dict like {"precision@5": ..., "ndcg@10": ..., "mrr": ...,
        "num_users_evaluated": ...}. Users with an empty relevant set are
        skipped (nothing to score against) and not counted.
    """
    k_values = list(k_values)
    max_k = max(k_values) if k_values else 0

    sums = {f"precision@{k}": 0.0 for k in k_values}
    sums.update({f"recall@{k}": 0.0 for k in k_values})
    sums.update({f"ndcg@{k}": 0.0 for k in k_values})
    sums.update({f"hr@{k}": 0.0 for k in k_values})
    mrr_sum = 0.0
    n_evaluated = 0

    for user_id, relevant in test_dict.items():
        if not relevant:
            continue
        recommended = recommend_fn(user_id)
        if max_k:
            recommended = list(recommended[:max_k])
        else:
            recommended = list(recommended)

        for k in k_values:
            sums[f"precision@{k}"] += precision_at_k(recommended, relevant, k)
            sums[f"recall@{k}"] += recall_at_k(recommended, relevant, k)
            sums[f"ndcg@{k}"] += ndcg_at_k(recommended, relevant, k)
            sums[f"hr@{k}"] += hit_rate_at_k(recommended, relevant, k)
        mrr_sum += mrr(recommended, relevant)
        n_evaluated += 1

    if n_evaluated == 0:
        results = {key: 0.0 for key in sums}
        results["mrr"] = 0.0
        results["num_users_evaluated"] = 0
        return results

    results = {key: total / n_evaluated for key, total in sums.items()}
    results["mrr"] = mrr_sum / n_evaluated
    results["num_users_evaluated"] = n_evaluated
    return results
