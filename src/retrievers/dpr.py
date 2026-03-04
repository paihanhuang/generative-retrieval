"""DPR bi-encoder retrieval using sentence-transformers.

Supports both pretrained (zero-shot) and fine-tuned modes.
"""

import logging
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from src.retrievers.base import EmbeddingRetriever, RetrievalResult
from src.indexing.faiss_index import FaissIndex

logger = logging.getLogger(__name__)


class DPRRetriever(EmbeddingRetriever):
    """Dense Passage Retrieval using sentence-transformers + FAISS."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_type: str = "FlatIP",
        nprobe: int = 10,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.faiss_index = FaissIndex(index_type=index_type, nprobe=nprobe)
        self.corpus_doc_ids: list[str] = []

    def fine_tune(
        self,
        queries: list[str],
        passages: list[str],
        epochs: int = 3,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        warmup_ratio: float = 0.1,
        output_path: str = "results/dpr_finetuned",
    ) -> dict:
        """Fine-tune the bi-encoder on query-passage pairs with in-batch negatives."""
        logger.info(f"Fine-tuning DPR on {len(queries)} pairs for {epochs} epochs")

        # Create training examples (positive pairs only — loss handles negatives)
        train_examples = [
            InputExample(texts=[q, p]) for q, p in zip(queries, passages)
        ]
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

        # In-batch negatives loss (MultipleNegativesRankingLoss)
        train_loss = losses.MultipleNegativesRankingLoss(self.model)

        warmup_steps = int(len(train_dataloader) * epochs * warmup_ratio)

        start = time.perf_counter()
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=output_path,
            show_progress_bar=True,
            optimizer_params={"lr": learning_rate},
        )
        train_time = time.perf_counter() - start

        logger.info(f"Fine-tuning complete in {train_time:.1f}s, saved to {output_path}")
        return {"train_time_s": train_time, "epochs": epochs, "n_pairs": len(queries)}

    def encode_corpus(self, passages: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode passages into dense vectors."""
        logger.info(f"Encoding {len(passages)} passages (batch_size={batch_size})")
        vectors = self.model.encode(
            passages,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.astype(np.float32)

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode queries into dense vectors."""
        vectors = self.model.encode(
            queries,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.astype(np.float32)

    def build_index(self, corpus_vectors: np.ndarray) -> None:
        """Build FAISS index from corpus vectors."""
        self.faiss_index.build(corpus_vectors, self.corpus_doc_ids)

    def search(
        self, query_vectors: np.ndarray, k: int = 100
    ) -> list[list[RetrievalResult]]:
        """Search index for top-k results per query."""
        results, latency = self.faiss_index.search(query_vectors, k)
        logger.info(f"Search complete: {len(query_vectors)} queries, {latency:.2f}ms/query")
        return results

    def run_pipeline(
        self,
        corpus: dict[str, str],
        queries: list[str],
        k: int = 100,
        encode_batch_size: int = 128,
    ) -> tuple[list[list[RetrievalResult]], dict]:
        """Run full embedding retrieval pipeline: encode → index → search.

        Returns: (results, profiling_info)
        """
        # Prepare corpus
        self.corpus_doc_ids = list(corpus.keys())
        corpus_texts = [corpus[did] for did in self.corpus_doc_ids]

        # Encode corpus
        t0 = time.perf_counter()
        corpus_vectors = self.encode_corpus(corpus_texts, batch_size=encode_batch_size)
        encode_time = time.perf_counter() - t0

        # Build index
        t0 = time.perf_counter()
        self.build_index(corpus_vectors)
        index_time = time.perf_counter() - t0

        # Encode queries and search
        t0 = time.perf_counter()
        query_vectors = self.encode_queries(queries, batch_size=encode_batch_size)
        search_results, search_latency = self.faiss_index.search(query_vectors, k)
        retrieval_time = time.perf_counter() - t0

        profiling = {
            "encode_corpus_s": encode_time,
            "build_index_s": index_time,
            "retrieval_s": retrieval_time,
            "mean_latency_ms": search_latency,
            "index_size_mb": self.faiss_index.size_mb(),
        }

        logger.info(
            f"Pipeline complete: encode={encode_time:.1f}s, "
            f"index={index_time:.1f}s, retrieval={retrieval_time:.1f}s"
        )
        return search_results, profiling

    def save(self, path: str) -> None:
        """Save model and index."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(out_dir / "model"))
        self.faiss_index.save(str(out_dir / "index"))

    def load(self, path: str) -> None:
        """Load model and index."""
        in_dir = Path(path)
        self.model = SentenceTransformer(str(in_dir / "model"), device=self.device)
        self.faiss_index.load(str(in_dir / "index"))
        self.corpus_doc_ids = self.faiss_index.doc_ids
