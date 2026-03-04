"""Unit tests for document ID assignment."""

import sys
sys.path.insert(0, ".")

import numpy as np
import pytest

from src.indexing.doc_id_assigner import AtomicIDAssigner, SemanticIDAssigner


class TestAtomicIDAssigner:
    def test_assign_unique_ids(self):
        assigner = AtomicIDAssigner(seed=42)
        doc_ids = [f"doc_{i}" for i in range(100)]
        id_map = assigner.assign(doc_ids)

        assert len(id_map) == 100
        assert len(set(id_map.values())) == 100  # all unique

    def test_deterministic(self):
        doc_ids = [f"doc_{i}" for i in range(50)]

        a1 = AtomicIDAssigner(seed=42)
        a2 = AtomicIDAssigner(seed=42)

        map1 = a1.assign(doc_ids)
        map2 = a2.assign(doc_ids)

        assert map1 == map2

    def test_different_seeds_different_ids(self):
        doc_ids = [f"doc_{i}" for i in range(50)]

        a1 = AtomicIDAssigner(seed=42)
        a2 = AtomicIDAssigner(seed=99)

        map1 = a1.assign(doc_ids)
        map2 = a2.assign(doc_ids)

        assert map1 != map2

    def test_single_doc(self):
        assigner = AtomicIDAssigner(seed=42)
        id_map = assigner.assign(["doc_0"])
        assert len(id_map) == 1
        assert id_map["doc_0"] == "0"

    def test_ids_are_string_integers(self):
        assigner = AtomicIDAssigner(seed=42)
        doc_ids = [f"doc_{i}" for i in range(20)]
        id_map = assigner.assign(doc_ids)

        for assigned_id in id_map.values():
            int(assigned_id)  # should not raise


class TestSemanticIDAssigner:
    def test_assign_unique_ids(self):
        rng = np.random.RandomState(42)
        n = 100
        dim = 32
        embeddings = rng.randn(n, dim).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n)]

        assigner = SemanticIDAssigner(n_clusters=10, max_depth=2, seed=42)
        id_map = assigner.assign(doc_ids, embeddings)

        assert len(id_map) == n
        assert len(set(id_map.values())) == n  # all unique after collision resolution

    def test_deterministic(self):
        rng = np.random.RandomState(42)
        n = 50
        embeddings = rng.randn(n, 16).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n)]

        a1 = SemanticIDAssigner(n_clusters=5, max_depth=2, seed=42)
        a2 = SemanticIDAssigner(n_clusters=5, max_depth=2, seed=42)

        map1 = a1.assign(doc_ids, embeddings)
        map2 = a2.assign(doc_ids, embeddings)

        assert map1 == map2

    def test_hierarchical_format(self):
        rng = np.random.RandomState(42)
        n = 50
        embeddings = rng.randn(n, 16).astype(np.float32)
        doc_ids = [f"doc_{i}" for i in range(n)]

        assigner = SemanticIDAssigner(n_clusters=10, max_depth=3, seed=42)
        id_map = assigner.assign(doc_ids, embeddings)

        # IDs should contain '-' separators (hierarchical)
        has_separator = any("-" in v for v in id_map.values())
        assert has_separator, "Semantic IDs should be hierarchical (contain '-')"

    def test_small_corpus(self):
        rng = np.random.RandomState(42)
        n = 3
        embeddings = rng.randn(n, 8).astype(np.float32)
        doc_ids = ["a", "b", "c"]

        assigner = SemanticIDAssigner(n_clusters=2, max_depth=2, seed=42)
        id_map = assigner.assign(doc_ids, embeddings)

        assert len(id_map) == 3
        assert len(set(id_map.values())) == 3
