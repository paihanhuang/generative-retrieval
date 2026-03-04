"""Unit tests for the evaluator module."""

import sys
sys.path.insert(0, ".")

import pytest

from src.retrievers.base import RetrievalResult
from src.evaluation.evaluator import Evaluator


class TestEvaluator:
    def setup_method(self):
        self.evaluator = Evaluator(metrics=["recip_rank", "recall_10", "ndcg_cut_10"])

    def test_perfect_retrieval(self):
        """When the relevant doc is ranked first, MRR@10 should be 1.0."""
        qrels = {"q_0": {"doc_1": 1}}
        results = [[
            RetrievalResult(doc_id="doc_1", score=0.9, rank=1),
            RetrievalResult(doc_id="doc_2", score=0.5, rank=2),
        ]]

        metrics = self.evaluator.evaluate(qrels, results, query_ids=["q_0"])
        assert metrics["recip_rank"] == 1.0
        assert metrics["recall_10"] == 1.0

    def test_no_relevant_retrieved(self):
        """When no relevant docs are retrieved, all metrics should be 0."""
        qrels = {"q_0": {"doc_1": 1}}
        results = [[
            RetrievalResult(doc_id="doc_99", score=0.9, rank=1),
            RetrievalResult(doc_id="doc_98", score=0.5, rank=2),
        ]]

        metrics = self.evaluator.evaluate(qrels, results, query_ids=["q_0"])
        assert metrics["recip_rank"] == 0.0
        assert metrics["recall_10"] == 0.0

    def test_relevant_at_rank_3(self):
        """MRR should be 1/3 when relevant doc is at rank 3."""
        qrels = {"q_0": {"doc_3": 1}}
        results = [[
            RetrievalResult(doc_id="doc_1", score=0.9, rank=1),
            RetrievalResult(doc_id="doc_2", score=0.7, rank=2),
            RetrievalResult(doc_id="doc_3", score=0.5, rank=3),
        ]]

        metrics = self.evaluator.evaluate(qrels, results, query_ids=["q_0"])
        assert abs(metrics["recip_rank"] - 1.0 / 3.0) < 1e-6

    def test_multiple_queries(self):
        """Test aggregation across multiple queries."""
        qrels = {
            "q_0": {"doc_1": 1},
            "q_1": {"doc_5": 1},
        }
        results = [
            [RetrievalResult(doc_id="doc_1", score=0.9, rank=1)],  # perfect
            [RetrievalResult(doc_id="doc_99", score=0.9, rank=1)],  # miss
        ]

        metrics = self.evaluator.evaluate(qrels, results, query_ids=["q_0", "q_1"])
        assert abs(metrics["recip_rank"] - 0.5) < 1e-6  # average of 1.0 and 0.0

    def test_empty_results(self):
        """Empty results should yield zero metrics."""
        qrels = {"q_0": {"doc_1": 1}}
        results = [[]]

        metrics = self.evaluator.evaluate(qrels, results, query_ids=["q_0"])
        assert metrics["recip_rank"] == 0.0

    def test_per_query_evaluation(self):
        """Per-query scores should be returned correctly."""
        qrels = {
            "q_0": {"doc_1": 1},
            "q_1": {"doc_5": 1},
        }
        results = [
            [RetrievalResult(doc_id="doc_1", score=0.9, rank=1)],
            [RetrievalResult(doc_id="doc_5", score=0.9, rank=1)],
        ]

        per_query = self.evaluator.evaluate_per_query(
            qrels, results, query_ids=["q_0", "q_1"]
        )
        assert "q_0" in per_query
        assert "q_1" in per_query
        assert per_query["q_0"]["recip_rank"] == 1.0
        assert per_query["q_1"]["recip_rank"] == 1.0

    def test_metrics_in_range(self):
        """All metrics should be between 0 and 1."""
        qrels = {"q_0": {"doc_3": 1}}
        results = [[
            RetrievalResult(doc_id="doc_1", score=0.9, rank=1),
            RetrievalResult(doc_id="doc_3", score=0.5, rank=2),
        ]]

        metrics = self.evaluator.evaluate(qrels, results, query_ids=["q_0"])
        for k, v in metrics.items():
            assert 0.0 <= v <= 1.0, f"{k}={v} out of range"
