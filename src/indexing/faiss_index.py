"""FAISS index builder and searcher for embedding retrieval."""

import logging
import os
import time
from pathlib import Path

import faiss
import numpy as np

from src.retrievers.base import RetrievalResult

logger = logging.getLogger(__name__)


class FaissIndex:
    """Wraps FAISS index construction, search, and persistence."""

    def __init__(self, index_type: str = "FlatIP", nprobe: int = 10):
        self.index_type = index_type
        self.nprobe = nprobe
        self.index: faiss.Index | None = None
        self.doc_ids: list[str] = []
        self.dim: int = 0

    def build(self, vectors: np.ndarray, doc_ids: list[str]) -> None:
        """Build index from corpus vectors.

        Args:
            vectors: (n_docs, dim) float32 array, must be L2-normalized for IP search
            doc_ids: list of doc ID strings, same order as vectors
        """
        assert len(vectors) == len(doc_ids), (
            f"vectors ({len(vectors)}) and doc_ids ({len(doc_ids)}) must match"
        )
        self.dim = vectors.shape[1]
        self.doc_ids = list(doc_ids)

        # Normalize for inner product (cosine similarity)
        faiss.normalize_L2(vectors)

        if self.index_type == "FlatIP":
            self.index = faiss.IndexFlatIP(self.dim)
        elif self.index_type == "IVFFlat":
            n_clusters = min(int(np.sqrt(len(vectors))), len(vectors) // 10)
            n_clusters = max(n_clusters, 1)
            quantizer = faiss.IndexFlatIP(self.dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.dim, n_clusters)
            self.index.nprobe = self.nprobe
            self.index.train(vectors)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        self.index.add(vectors)
        logger.info(
            f"Built {self.index_type} index: {self.index.ntotal} vectors, dim={self.dim}"
        )

    def search(
        self, query_vectors: np.ndarray, k: int = 100
    ) -> tuple[list[list[RetrievalResult]], float]:
        """Search index for top-k results per query.

        Returns:
            results: list of lists of RetrievalResult
            latency_ms: mean per-query latency in milliseconds
        """
        assert self.index is not None, "Index not built — call build() first"

        faiss.normalize_L2(query_vectors)

        start = time.perf_counter()
        scores, indices = self.index.search(query_vectors, k)
        elapsed = time.perf_counter() - start

        n_queries = len(query_vectors)
        latency_ms = (elapsed / n_queries) * 1000

        results = []
        for q_idx in range(n_queries):
            query_results = []
            for rank, (score, doc_idx) in enumerate(
                zip(scores[q_idx], indices[q_idx])
            ):
                if doc_idx < 0:  # FAISS returns -1 for missing results
                    continue
                query_results.append(RetrievalResult(
                    doc_id=self.doc_ids[doc_idx],
                    score=float(score),
                    rank=rank + 1,
                ))
            results.append(query_results)

        return results, latency_ms

    def save(self, path: str) -> None:
        """Save index and doc ID mapping to disk."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(out_dir / "index.faiss"))

        import json
        with open(out_dir / "doc_ids.json", "w") as f:
            json.dump(self.doc_ids, f)

        logger.info(f"Saved FAISS index to {out_dir}")

    def load(self, path: str) -> None:
        """Load index and doc ID mapping from disk."""
        in_dir = Path(path)

        self.index = faiss.read_index(str(in_dir / "index.faiss"))
        self.dim = self.index.d

        import json
        with open(in_dir / "doc_ids.json") as f:
            self.doc_ids = json.load(f)

        logger.info(f"Loaded FAISS index: {self.index.ntotal} vectors")

    def size_mb(self) -> float:
        """Estimate index size in MB."""
        if self.index is None:
            return 0.0
        # Rough estimate: n_vectors * dim * 4 bytes (float32)
        return (self.index.ntotal * self.dim * 4) / (1024 * 1024)
