"""DSI (Differentiable Search Index) generative retriever.

Fine-tunes a T5 model to directly generate document IDs given a query.
Supports atomic and semantic doc ID schemes.
"""

import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    get_linear_schedule_with_warmup,
)

from src.retrievers.base import GenerativeRetriever, RetrievalResult

logger = logging.getLogger(__name__)


class QueryDocIDDataset(Dataset):
    """Dataset of (query, doc_id_string) pairs for T5 training."""

    def __init__(
        self,
        queries: list[str],
        doc_ids: list[str],
        tokenizer: T5Tokenizer,
        max_query_len: int = 64,
        max_id_len: int = 10,
    ):
        self.queries = queries
        self.doc_ids = doc_ids
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len
        self.max_id_len = max_id_len

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        query = self.queries[idx]
        doc_id = self.doc_ids[idx]

        input_enc = self.tokenizer(
            query,
            max_length=self.max_query_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        target_enc = self.tokenizer(
            doc_id,
            max_length=self.max_id_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Replace padding token IDs with -100 so they are ignored in loss
        labels = target_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_enc["input_ids"].squeeze(),
            "attention_mask": input_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


class DSIRetriever(GenerativeRetriever):
    """Differentiable Search Index using T5 seq2seq model."""

    def __init__(
        self,
        model_name: str = "t5-small",
        max_doc_id_length: int = 10,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.max_doc_id_length = max_doc_id_length
        self.device = device

        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.to(device)

        # Valid doc IDs for constrained decoding
        self.valid_doc_ids: set[str] = set()
        self.id_to_original: dict[str, str] = {}  # assigned_id -> original_doc_id

    def set_doc_id_mapping(self, id_map: dict[str, str]) -> None:
        """Register the doc ID mapping (original_doc_id -> assigned_id).

        This is needed for constrained decoding and result mapping.
        """
        self.id_to_original = {v: k for k, v in id_map.items()}
        self.valid_doc_ids = set(id_map.values())
        logger.info(f"Registered {len(self.valid_doc_ids)} valid doc IDs")

    def train(
        self,
        queries: list[str],
        doc_ids: list[str],
        val_queries: list[str] | None = None,
        val_doc_ids: list[str] | None = None,
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 5e-4,
        warmup_ratio: float = 0.05,
        **kwargs,
    ) -> dict:
        """Train T5 to map queries -> doc ID strings."""
        logger.info(
            f"Training DSI: {len(queries)} pairs, {epochs} epochs, "
            f"lr={learning_rate}, batch_size={batch_size}"
        )

        dataset = QueryDocIDDataset(
            queries, doc_ids, self.tokenizer,
            max_id_len=self.max_doc_id_length,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(dataloader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, warmup_steps, total_steps
        )

        self.model.train()
        start = time.perf_counter()
        loss_history = []

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                loss = outputs.loss
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            loss_history.append(avg_loss)
            logger.info(f"Epoch {epoch+1}/{epochs} — loss: {avg_loss:.4f}")

        train_time = time.perf_counter() - start
        logger.info(f"Training complete in {train_time:.1f}s")

        return {
            "train_time_s": train_time,
            "epochs": epochs,
            "final_loss": loss_history[-1] if loss_history else None,
            "loss_history": loss_history,
        }

    def retrieve(
        self, queries: list[str], k: int = 100
    ) -> list[list[RetrievalResult]]:
        """Generate doc IDs for queries via beam search."""
        self.model.eval()
        all_results = []

        beam_size = min(k * 2, 200)  # over-generate to get k valid results

        start = time.perf_counter()

        with torch.no_grad():
            for query in queries:
                inputs = self.tokenizer(
                    query,
                    max_length=64,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model.generate(
                    **inputs,
                    max_length=self.max_doc_id_length,
                    num_beams=beam_size,
                    num_return_sequences=beam_size,
                    return_dict_in_generate=True,
                    output_scores=True,
                    early_stopping=True,
                )

                # Decode generated sequences
                generated_ids = self.tokenizer.batch_decode(
                    outputs.sequences, skip_special_tokens=True
                )

                # Compute sequence scores
                if hasattr(outputs, "sequences_scores") and outputs.sequences_scores is not None:
                    scores = outputs.sequences_scores.cpu().numpy()
                else:
                    scores = np.zeros(len(generated_ids))

                # Filter to valid doc IDs and deduplicate
                seen = set()
                query_results = []

                for gen_id, score in zip(generated_ids, scores):
                    gen_id = gen_id.strip()

                    # Map back to original doc ID
                    if gen_id in self.id_to_original and gen_id not in seen:
                        seen.add(gen_id)
                        original_doc_id = self.id_to_original[gen_id]
                        query_results.append(RetrievalResult(
                            doc_id=original_doc_id,
                            score=float(score),
                            rank=len(query_results) + 1,
                        ))

                    if len(query_results) >= k:
                        break

                all_results.append(query_results)

        elapsed = time.perf_counter() - start
        n_queries = len(queries)
        latency_ms = (elapsed / max(n_queries, 1)) * 1000

        logger.info(
            f"Retrieval complete: {n_queries} queries, "
            f"{latency_ms:.1f}ms/query, "
            f"avg results: {np.mean([len(r) for r in all_results]):.1f}/{k}"
        )

        return all_results

    def save(self, path: str) -> None:
        """Save model, tokenizer, and doc ID mapping."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out_dir / "model"))
        self.tokenizer.save_pretrained(str(out_dir / "model"))

        import json
        with open(out_dir / "id_mapping.json", "w") as f:
            json.dump(self.id_to_original, f)

        logger.info(f"Saved DSI model to {out_dir}")

    def load(self, path: str) -> None:
        """Load model, tokenizer, and doc ID mapping."""
        in_dir = Path(path)
        self.model = T5ForConditionalGeneration.from_pretrained(str(in_dir / "model"))
        self.tokenizer = T5Tokenizer.from_pretrained(str(in_dir / "model"))
        self.model.to(self.device)

        import json
        with open(in_dir / "id_mapping.json") as f:
            self.id_to_original = json.load(f)
        self.valid_doc_ids = set(self.id_to_original.keys())

        logger.info(f"Loaded DSI model from {in_dir}")
