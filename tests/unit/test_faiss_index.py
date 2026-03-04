"""Unit tests for the FAISS index module."""

import sys
sys.path.insert(0, ".")

import numpy as np
import pytest

from src.indexing.faiss_index import FaissIndex


class TestFaissIndex:
    def test_build_and_search_flat(self):
        """FlatIP should return exact results."""
        rng = np.random.RandomState(42)
        n_docs = 100
        dim = 32
        corpus_vectors = rng.randn(n_docs, dim).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n_docs)]

        index = FaissIndex(index_type="FlatIP")
        index.build(corpus_vectors, doc_ids)

        # Search with the first corpus vector — should return itself as top-1
        query = corpus_vectors[:1].copy()
        results, latency = index.search(query, k=5)

        assert len(results) == 1
        assert len(results[0]) == 5
        assert results[0][0].doc_id == "doc_0"  # top result should be itself
        assert latency >= 0

    def test_search_returns_k_results(self):
        rng = np.random.RandomState(42)
        n_docs = 50
        dim = 16
        vectors = rng.randn(n_docs, dim).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n_docs)]

        index = FaissIndex(index_type="FlatIP")
        index.build(vectors, doc_ids)

        query = rng.randn(1, dim).astype(np.float32)
        results, _ = index.search(query, k=10)

        assert len(results[0]) == 10

    def test_search_k_larger_than_corpus(self):
        rng = np.random.RandomState(42)
        n_docs = 5
        dim = 8
        vectors = rng.randn(n_docs, dim).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n_docs)]

        index = FaissIndex(index_type="FlatIP")
        index.build(vectors, doc_ids)

        query = rng.randn(1, dim).astype(np.float32)
        results, _ = index.search(query, k=100)

        assert len(results[0]) <= n_docs

    def test_multiple_queries(self):
        rng = np.random.RandomState(42)
        n_docs = 100
        dim = 16
        vectors = rng.randn(n_docs, dim).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n_docs)]

        index = FaissIndex(index_type="FlatIP")
        index.build(vectors, doc_ids)

        queries = rng.randn(5, dim).astype(np.float32)
        results, _ = index.search(queries, k=3)

        assert len(results) == 5
        for r in results:
            assert len(r) == 3

    def test_scores_are_sorted(self):
        rng = np.random.RandomState(42)
        vectors = rng.randn(50, 16).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(50)]

        index = FaissIndex(index_type="FlatIP")
        index.build(vectors, doc_ids)

        query = rng.randn(1, 16).astype(np.float32)
        results, _ = index.search(query, k=10)

        scores = [r.score for r in results[0]]
        assert scores == sorted(scores, reverse=True)

    def test_size_mb(self):
        rng = np.random.RandomState(42)
        vectors = rng.randn(1000, 64).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(1000)]

        index = FaissIndex(index_type="FlatIP")
        index.build(vectors, doc_ids)

        size = index.size_mb()
        expected = (1000 * 64 * 4) / (1024 * 1024)
        assert abs(size - expected) < 0.01

    def test_save_and_load(self, tmp_path):
        rng = np.random.RandomState(42)
        vectors = rng.randn(20, 8).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(20)]

        index = FaissIndex(index_type="FlatIP")
        index.build(vectors, doc_ids)

        # Save
        save_path = str(tmp_path / "test_index")
        index.save(save_path)

        # Load into new instance
        index2 = FaissIndex(index_type="FlatIP")
        index2.load(save_path)

        assert index2.index.ntotal == 20
        assert len(index2.doc_ids) == 20

    def test_ivfflat_index(self):
        rng = np.random.RandomState(42)
        n_docs = 200
        dim = 16
        vectors = rng.randn(n_docs, dim).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n_docs)]

        index = FaissIndex(index_type="IVFFlat", nprobe=10)
        index.build(vectors, doc_ids)

        query = rng.randn(1, dim).astype(np.float32)
        results, _ = index.search(query, k=5)

        assert len(results[0]) == 5
