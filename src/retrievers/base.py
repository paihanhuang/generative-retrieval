"""Abstract interfaces for retrieval approaches.

All retrieval implementations must conform to these interfaces to ensure
fair, symmetric comparison between embedding and generative approaches.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class RetrievalResult:
    """A single retrieved document with score."""
    doc_id: str
    score: float
    rank: int


@dataclass
class ExperimentMetrics:
    """Container for evaluation metrics + profiling data."""
    accuracy: dict[str, float]    # {"mrr_cut_10": 0.35, "recall_10": 0.52, ...}
    latency_ms: float             # mean query latency in milliseconds
    throughput_qps: float         # queries per second
    index_size_mb: float          # size of index/model on disk
    peak_memory_mb: float         # peak RAM usage during inference
    train_time_s: float | None    # training time in seconds (None if pretrained)
    gpu_hours: float | None       # total GPU/NPU compute time


class EmbeddingRetriever(ABC):
    """Interface for embedding-based (bi-encoder) retrieval."""

    @abstractmethod
    def encode_corpus(self, passages: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode corpus passages into dense vectors.

        Returns: numpy array of shape (n_passages, embedding_dim)
        """
        ...

    @abstractmethod
    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode queries into dense vectors.

        Returns: numpy array of shape (n_queries, embedding_dim)
        """
        ...

    @abstractmethod
    def build_index(self, corpus_vectors: np.ndarray) -> None:
        """Build a search index from corpus vectors."""
        ...

    @abstractmethod
    def search(self, query_vectors: np.ndarray, k: int = 100) -> list[list[RetrievalResult]]:
        """Search the index for top-k results per query.

        Returns: list of lists of RetrievalResult, one per query.
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model and index to disk."""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model and index from disk."""
        ...


class GenerativeRetriever(ABC):
    """Interface for generative (seq2seq) retrieval."""

    @abstractmethod
    def train(
        self,
        queries: list[str],
        doc_ids: list[str],
        val_queries: list[str] | None = None,
        val_doc_ids: list[str] | None = None,
        **kwargs,
    ) -> dict:
        """Train the generative model on query -> doc_id pairs.

        Returns: training metrics dict (loss, epochs, etc.)
        """
        ...

    @abstractmethod
    def retrieve(self, queries: list[str], k: int = 100) -> list[list[RetrievalResult]]:
        """Generate doc IDs for queries via beam search.

        Returns: list of lists of RetrievalResult, one per query.
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model checkpoint to disk."""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model checkpoint from disk."""
        ...
