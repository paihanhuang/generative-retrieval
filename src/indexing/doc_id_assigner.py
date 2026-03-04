"""Document ID assignment schemes for generative retrieval.

Maps documents to target sequences that a seq2seq model learns to generate.
Three schemes: atomic (random int), semantic (k-means cluster path),
and naive (sequential int for testing).
"""

import logging

import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


class AtomicIDAssigner:
    """Assigns each document a unique random integer ID.

    The simplest scheme — doc IDs are arbitrary integers with no semantic meaning.
    The model must memorize the mapping entirely.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.id_map: dict[str, str] = {}  # original doc_id -> assigned string ID

    def assign(self, doc_ids: list[str]) -> dict[str, str]:
        """Assign atomic IDs to documents.

        Returns: mapping from original doc_id to string representation of integer ID.
        """
        rng = np.random.RandomState(self.seed)
        n = len(doc_ids)

        # Generate unique random permutation
        perm = rng.permutation(n)

        self.id_map = {}
        for orig_id, assigned_int in zip(doc_ids, perm):
            self.id_map[orig_id] = str(int(assigned_int))

        # Verify uniqueness
        assigned = set(self.id_map.values())
        assert len(assigned) == n, f"ID collision: {n} docs but {len(assigned)} unique IDs"

        logger.info(f"Assigned {n} atomic IDs (range: 0-{n-1})")
        return self.id_map


class SemanticIDAssigner:
    """Assigns hierarchical IDs based on k-means clustering of embeddings.

    Documents with similar content get similar ID prefixes, giving the seq2seq
    model structural signal about document relatedness.

    Example: document → cluster 3 → sub-cluster 17 → leaf 5 → ID "3-17-5"
    """

    def __init__(self, n_clusters: int = 100, max_depth: int = 3, seed: int = 42):
        self.n_clusters = n_clusters
        self.max_depth = max_depth
        self.seed = seed
        self.id_map: dict[str, str] = {}

    def assign(
        self,
        doc_ids: list[str],
        embeddings: np.ndarray,
    ) -> dict[str, str]:
        """Assign semantic hierarchical IDs based on embedding clusters.

        Args:
            doc_ids: original document IDs
            embeddings: (n_docs, dim) matrix of document embeddings

        Returns: mapping from original doc_id to hierarchical string ID (e.g., "3-17-5")
        """
        assert len(doc_ids) == len(embeddings)
        n = len(doc_ids)

        # Determine cluster sizes per level
        # e.g., 10K docs with n_clusters=100 → level 1: 100 clusters, level 2: ~100 per cluster
        k_per_level = int(np.ceil(n ** (1.0 / self.max_depth)))
        k_per_level = max(k_per_level, 2)

        logger.info(
            f"Assigning semantic IDs: {n} docs, depth={self.max_depth}, "
            f"k_per_level={k_per_level}"
        )

        # Start with all documents
        labels = self._recursive_cluster(
            embeddings, depth=0, k=k_per_level, prefix=""
        )

        self.id_map = {}
        for orig_id, label in zip(doc_ids, labels):
            self.id_map[orig_id] = label

        # Verify uniqueness — append sequential suffix if collisions exist
        self._resolve_collisions()

        logger.info(f"Assigned {n} semantic IDs (sample: {list(self.id_map.values())[:3]})")
        return self.id_map

    def _recursive_cluster(
        self, embeddings: np.ndarray, depth: int, k: int, prefix: str
    ) -> list[str]:
        """Recursively cluster embeddings to build hierarchical IDs."""
        n = len(embeddings)

        if depth >= self.max_depth or n <= 1:
            # Leaf level — assign sequential IDs within this cluster
            return [f"{prefix}{i}" for i in range(n)]

        # Adjust k if fewer points than clusters
        actual_k = min(k, n)
        if actual_k <= 1:
            return [f"{prefix}0-{i}" for i in range(n)]

        kmeans = KMeans(n_clusters=actual_k, random_state=self.seed, n_init=3)
        cluster_labels = kmeans.fit_predict(embeddings)

        result = [""] * n
        for c in range(actual_k):
            mask = cluster_labels == c
            if not np.any(mask):
                continue
            indices = np.where(mask)[0]
            sub_embeddings = embeddings[mask]
            sub_prefix = f"{prefix}{c}-" if prefix or depth > 0 else f"{c}-"

            sub_labels = self._recursive_cluster(
                sub_embeddings, depth + 1, k, sub_prefix
            )

            for idx, label in zip(indices, sub_labels):
                result[idx] = label

        return result

    def _resolve_collisions(self) -> None:
        """Append suffix to any colliding IDs to ensure uniqueness."""
        seen: dict[str, list[str]] = {}
        for orig_id, assigned_id in self.id_map.items():
            seen.setdefault(assigned_id, []).append(orig_id)

        collisions = 0
        for assigned_id, orig_ids in seen.items():
            if len(orig_ids) > 1:
                for i, orig_id in enumerate(orig_ids[1:], start=1):
                    self.id_map[orig_id] = f"{assigned_id}{i}"
                    collisions += 1

        if collisions > 0:
            logger.warning(f"Resolved {collisions} doc ID collisions with suffixes")
