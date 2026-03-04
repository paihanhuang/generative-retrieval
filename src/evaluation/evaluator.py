"""Unified evaluation using pytrec_eval.

Computes IR metrics (MRR, Recall, NDCG) identically for both approaches
to ensure fair comparison.
"""

import logging
from collections import defaultdict

import pytrec_eval

from src.retrievers.base import RetrievalResult

logger = logging.getLogger(__name__)


class Evaluator:
    """Computes IR metrics from retrieval results using pytrec_eval."""

    def __init__(self, metrics: list[str] | None = None):
        self.metrics = metrics or [
            "recip_rank",
            "recall_10",
            "recall_100",
            "ndcg_cut_10",
        ]

    def evaluate(
        self,
        qrels: dict[str, dict[str, int]],
        results: list[list[RetrievalResult]],
        query_ids: list[str] | None = None,
    ) -> dict[str, float]:
        """Evaluate retrieval results against ground truth.

        Args:
            qrels: {query_id: {doc_id: relevance}} ground truth
            results: list of retrieval results, one per query
            query_ids: optional explicit query IDs (defaults to q_0, q_1, ...)

        Returns: {metric_name: mean_score} averaged across queries
        """
        if query_ids is None:
            query_ids = [f"q_{i}" for i in range(len(results))]

        assert len(results) == len(query_ids), (
            f"results ({len(results)}) and query_ids ({len(query_ids)}) must match"
        )

        # Convert results to pytrec_eval format: {query_id: {doc_id: score}}
        run = {}
        for qid, query_results in zip(query_ids, results):
            run[qid] = {}
            for r in query_results:
                run[qid][r.doc_id] = float(r.score)

        # Only evaluate queries that have qrels
        filtered_qrels = {qid: docs for qid, docs in qrels.items() if qid in run}
        filtered_run = {qid: docs for qid, docs in run.items() if qid in qrels}

        if not filtered_qrels:
            logger.warning("No overlapping query IDs between qrels and results")
            return {m: 0.0 for m in self.metrics}

        # Build pytrec_eval evaluator
        evaluator = pytrec_eval.RelevanceEvaluator(filtered_qrels, set(self.metrics))
        per_query_scores = evaluator.evaluate(filtered_run)

        # Aggregate: mean across queries
        aggregated = defaultdict(float)
        n_queries = len(per_query_scores)

        for qid, scores in per_query_scores.items():
            for metric, value in scores.items():
                aggregated[metric] += value

        result = {metric: aggregated[metric] / max(n_queries, 1) for metric in self.metrics}

        logger.info(
            f"Evaluation ({n_queries} queries): "
            + ", ".join(f"{k}={v:.4f}" for k, v in result.items())
        )

        return result

    def evaluate_per_query(
        self,
        qrels: dict[str, dict[str, int]],
        results: list[list[RetrievalResult]],
        query_ids: list[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Same as evaluate() but returns per-query scores for significance testing."""
        if query_ids is None:
            query_ids = [f"q_{i}" for i in range(len(results))]

        run = {}
        for qid, query_results in zip(query_ids, results):
            run[qid] = {r.doc_id: float(r.score) for r in query_results}

        filtered_qrels = {qid: docs for qid, docs in qrels.items() if qid in run}
        filtered_run = {qid: docs for qid, docs in run.items() if qid in qrels}

        evaluator = pytrec_eval.RelevanceEvaluator(filtered_qrels, set(self.metrics))
        return evaluator.evaluate(filtered_run)
