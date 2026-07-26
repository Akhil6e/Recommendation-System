"""Unit tests for src/eval/metrics.py against hand-computed toy cases.

This is the cheap insurance the whole project's credibility rests on --
if these pass, the SVD-vs-GRU comparison in artifacts/results.json is
built on correct arithmetic.
"""
import math

import pytest

from src.eval.metrics import (
    evaluate_model,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestPrecisionAtK:
    def test_basic(self):
        assert precision_at_k([1, 2, 3, 4], {2, 4}, k=4) == pytest.approx(0.5)

    def test_partial_k(self):
        assert precision_at_k([1, 2, 3, 4], {2, 4}, k=2) == pytest.approx(0.5)

    def test_no_hits(self):
        assert precision_at_k([1, 2, 3], {9, 10}, k=3) == 0.0

    def test_all_hits(self):
        assert precision_at_k([1, 2], {1, 2}, k=2) == 1.0

    def test_empty_recommended(self):
        assert precision_at_k([], {1, 2}, k=5) == 0.0

    def test_k_larger_than_list(self):
        # only 2 items available even though k=10 -> precision over the
        # items actually returned, not padded with misses to k.
        assert precision_at_k([1, 2], {1}, k=10) == pytest.approx(0.5)

    def test_k_zero(self):
        assert precision_at_k([1, 2, 3], {1}, k=0) == 0.0


class TestRecallAtK:
    def test_basic(self):
        # recommended [1,2,3,4], relevant {2,4}, k=2 -> only item 2 (idx 1)
        # captured out of 2 relevant items -> 0.5
        assert recall_at_k([1, 2, 3, 4], {2, 4}, k=2) == pytest.approx(0.5)

    def test_full_capture(self):
        assert recall_at_k([1, 2, 3, 4], {2, 4}, k=4) == pytest.approx(1.0)

    def test_empty_relevant(self):
        assert recall_at_k([1, 2, 3], set(), k=3) == 0.0

    def test_empty_recommended(self):
        assert recall_at_k([], {1, 2}, k=5) == 0.0

    def test_k_larger_than_list(self):
        assert recall_at_k([1, 2], {1, 2, 3}, k=10) == pytest.approx(2 / 3)


class TestHitRateAtK:
    def test_present(self):
        assert hit_rate_at_k([1, 2, 3], {3, 9}, k=3) == 1.0

    def test_absent(self):
        assert hit_rate_at_k([1, 2, 3], {9, 10}, k=3) == 0.0

    def test_present_but_outside_k(self):
        assert hit_rate_at_k([1, 2, 3, 4], {4}, k=2) == 0.0

    def test_empty_recommended(self):
        assert hit_rate_at_k([], {1}, k=5) == 0.0

    def test_empty_relevant(self):
        assert hit_rate_at_k([1, 2, 3], set(), k=3) == 0.0


class TestNdcgAtK:
    def test_single_relevant_at_rank_1(self):
        assert ndcg_at_k([1, 2, 3], {1}, k=3) == pytest.approx(1.0)

    def test_single_relevant_at_rank_2(self):
        assert ndcg_at_k([2, 1, 3], {1}, k=3) == pytest.approx(1 / math.log2(3))

    def test_not_in_top_k(self):
        assert ndcg_at_k([2, 3, 4], {1}, k=3) == 0.0

    def test_empty_relevant(self):
        assert ndcg_at_k([1, 2, 3], set(), k=3) == 0.0

    def test_multi_relevant_known_idcg(self):
        # relevant = {1, 3}; recommended = [2, 1, 4, 3] -> hits at ranks 2, 4
        # DCG = 1/log2(3) + 1/log2(5)
        # IDCG (2 relevant items, ideal ranking puts both at ranks 1, 2):
        #   1/log2(2) + 1/log2(3)
        recommended = [2, 1, 4, 3]
        relevant = {1, 3}
        dcg = 1 / math.log2(3) + 1 / math.log2(5)
        idcg = 1 / math.log2(2) + 1 / math.log2(3)
        expected = dcg / idcg
        assert ndcg_at_k(recommended, relevant, k=4) == pytest.approx(expected)

    def test_k_larger_than_list(self):
        assert ndcg_at_k([1], {1}, k=10) == pytest.approx(1.0)


class TestMrr:
    def test_first_relevant_at_rank_3(self):
        assert mrr([9, 8, 1, 7], {1, 2}) == pytest.approx(1 / 3)

    def test_first_relevant_at_rank_1(self):
        assert mrr([1, 2, 3], {1}) == pytest.approx(1.0)

    def test_none_present(self):
        assert mrr([1, 2, 3], {9, 10}) == 0.0

    def test_empty_recommended(self):
        assert mrr([], {1}) == 0.0

    def test_empty_relevant(self):
        assert mrr([1, 2, 3], set()) == 0.0


class TestEvaluateModel:
    def test_aggregates_across_users(self):
        # Two users, deterministic recommend_fn, check averaging + counts.
        recs = {1: [10, 20, 30], 2: [40, 50, 60]}
        test_dict = {1: {10}, 2: {60}}

        def recommend_fn(user_id):
            return recs[user_id]

        results = evaluate_model(recommend_fn, test_dict, k_values=[1, 3])

        # user 1: hit at rank 1 for both k -> hr@1=1, hr@3=1, ndcg@1=1, ndcg@3=1
        # user 2: hit at rank 3 -> hr@1=0, hr@3=1, ndcg@1=0, ndcg@3=1/log2(4)
        assert results["hr@1"] == pytest.approx(0.5)
        assert results["hr@3"] == pytest.approx(1.0)
        assert results["mrr"] == pytest.approx((1.0 + 1 / 3) / 2)
        assert results["num_users_evaluated"] == 2

    def test_skips_users_with_no_relevant_items(self):
        recs = {1: [1, 2, 3], 2: [4, 5, 6]}
        test_dict = {1: {1}, 2: set()}

        def recommend_fn(user_id):
            return recs[user_id]

        results = evaluate_model(recommend_fn, test_dict, k_values=[3])
        assert results["num_users_evaluated"] == 1
        assert results["hr@3"] == pytest.approx(1.0)

    def test_empty_test_dict(self):
        results = evaluate_model(lambda u: [], {}, k_values=[5, 10])
        assert results["num_users_evaluated"] == 0
        assert results["mrr"] == 0.0
        assert results["hr@5"] == 0.0
