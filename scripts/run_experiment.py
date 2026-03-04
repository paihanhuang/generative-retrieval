#!/usr/bin/env python3
"""Run the full comparison experiment: embedding vs generative retrieval.

Usage:
    python scripts/run_experiment.py --config configs/nq10k_experiment.yaml
    python scripts/run_experiment.py --config configs/nq10k_experiment.yaml --smoke-test
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# Add project root to path
sys.path.insert(0, ".")

from src.data.loader import load_nq_subset, split_dataset, load_saved_dataset
from src.retrievers.dpr import DPRRetriever
from src.retrievers.dsi import DSIRetriever
from src.indexing.doc_id_assigner import AtomicIDAssigner, SemanticIDAssigner
from src.evaluation.evaluator import Evaluator
from src.evaluation.comparator import ApproachResult, compare_results, save_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Note: torch.backends.cudnn.deterministic is only relevant for CUDA
    logger.info(f"Random seed set to {seed}")


def load_config(config_path: str, smoke_test: bool = False) -> dict:
    """Load experiment config from YAML, with smoke test overrides."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if smoke_test:
        smoke = config.get("smoke_test", {})
        config["dataset"]["subset_size"] = smoke.get("subset_size", 100)
        config["generative"]["epochs"] = smoke.get("epochs", 2)
        config["generative"]["beam_size"] = smoke.get("beam_size", 10)
        config["embedding"]["finetuned"]["epochs"] = 1
        logger.info("SMOKE TEST mode: using reduced parameters")

    return config


def get_model_size_mb(path: str) -> float:
    """Compute total size of model files in MB."""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total / (1024 * 1024)


def run_embedding_pretrained(
    config: dict, corpus: dict, test_queries: list, test_qrels: dict, evaluator: Evaluator,
) -> ApproachResult:
    """Pipeline A: Pretrained embedding retrieval (zero-shot)."""
    logger.info("=" * 60)
    logger.info("PIPELINE A: Embedding Retrieval (Pretrained / Zero-Shot)")
    logger.info("=" * 60)

    emb_config = config["embedding"]["pretrained"]
    output_dir = Path(config["experiment"]["output_dir"]) / "embedding_pretrained"

    retriever = DPRRetriever(
        model_name=emb_config["model_name"],
        index_type=config["embedding"]["index"]["type"],
        nprobe=config["embedding"]["index"]["nprobe"],
        device=config["experiment"]["device"],
    )

    # Run pipeline
    results, profiling = retriever.run_pipeline(
        corpus=corpus,
        queries=test_queries,
        k=100,
        encode_batch_size=emb_config["batch_size"],
    )

    # Evaluate
    query_ids = [f"q_{i}" for i in range(len(test_queries))]
    metrics = evaluator.evaluate(test_qrels, results, query_ids)

    # Save
    retriever.save(str(output_dir))

    return ApproachResult(
        name="MiniLM (zero-shot)",
        approach_type="embedding",
        metrics=metrics,
        latency_ms=profiling["mean_latency_ms"],
        index_size_mb=profiling["index_size_mb"],
        model_size_mb=get_model_size_mb(str(output_dir)),
        train_time_s=None,
        extra={"model": emb_config["model_name"], "index_type": config["embedding"]["index"]["type"]},
    )


def run_embedding_finetuned(
    config: dict, corpus: dict,
    train_queries: list, train_passages: list,
    test_queries: list, test_qrels: dict,
    evaluator: Evaluator,
) -> ApproachResult:
    """Pipeline B: Fine-tuned DPR embedding retrieval."""
    logger.info("=" * 60)
    logger.info("PIPELINE B: Embedding Retrieval (Fine-tuned DPR)")
    logger.info("=" * 60)

    ft_config = config["embedding"]["finetuned"]
    output_dir = Path(config["experiment"]["output_dir"]) / "embedding_finetuned"

    retriever = DPRRetriever(
        model_name=ft_config["base_model"],
        index_type=config["embedding"]["index"]["type"],
        nprobe=config["embedding"]["index"]["nprobe"],
        device=config["experiment"]["device"],
    )

    # Fine-tune
    train_metrics = retriever.fine_tune(
        queries=train_queries,
        passages=train_passages,
        epochs=ft_config["epochs"],
        batch_size=ft_config["batch_size"],
        learning_rate=ft_config["learning_rate"],
        warmup_ratio=ft_config["warmup_ratio"],
        output_path=str(output_dir / "model"),
    )

    # Reload fine-tuned model
    from sentence_transformers import SentenceTransformer
    retriever.model = SentenceTransformer(str(output_dir / "model"), device=config["experiment"]["device"])

    # Run pipeline
    results, profiling = retriever.run_pipeline(
        corpus=corpus,
        queries=test_queries,
        k=100,
        encode_batch_size=ft_config["batch_size"],
    )

    # Evaluate
    query_ids = [f"q_{i}" for i in range(len(test_queries))]
    metrics = evaluator.evaluate(test_qrels, results, query_ids)

    # Save
    retriever.save(str(output_dir))

    return ApproachResult(
        name="DPR (fine-tuned)",
        approach_type="embedding",
        metrics=metrics,
        latency_ms=profiling["mean_latency_ms"],
        index_size_mb=profiling["index_size_mb"],
        model_size_mb=get_model_size_mb(str(output_dir)),
        train_time_s=train_metrics["train_time_s"],
        extra={"model": ft_config["base_model"], "epochs": ft_config["epochs"]},
    )


def run_generative_dsi(
    config: dict, corpus: dict,
    train_queries: list, train_doc_ids: list,
    test_queries: list, test_qrels: dict,
    evaluator: Evaluator,
    doc_id_scheme: str = "atomic",
    corpus_embeddings: np.ndarray | None = None,
) -> ApproachResult:
    """Pipeline C/D: Generative retrieval (DSI) with specified doc ID scheme."""
    logger.info("=" * 60)
    logger.info(f"PIPELINE: Generative Retrieval (DSI — {doc_id_scheme} IDs)")
    logger.info("=" * 60)

    gen_config = config["generative"]
    output_dir = Path(config["experiment"]["output_dir"]) / f"dsi_{doc_id_scheme}"

    # 1. Assign doc IDs
    all_doc_ids = list(corpus.keys())

    if doc_id_scheme == "atomic":
        assigner = AtomicIDAssigner(seed=config["experiment"]["seed"])
        id_map = assigner.assign(all_doc_ids)
    elif doc_id_scheme == "semantic":
        assigner = SemanticIDAssigner(
            n_clusters=gen_config.get("semantic_clusters", 100),
            seed=config["experiment"]["seed"],
        )
        if corpus_embeddings is None:
            raise ValueError("Semantic IDs require corpus embeddings")
        id_map = assigner.assign(all_doc_ids, corpus_embeddings)
    else:
        raise ValueError(f"Unknown doc ID scheme: {doc_id_scheme}")

    # 2. Map training doc IDs to assigned IDs
    train_assigned_ids = [id_map.get(did, str(did)) for did in train_doc_ids]

    # 3. Create and train DSI retriever
    retriever = DSIRetriever(
        model_name=gen_config["model_name"],
        max_doc_id_length=gen_config["max_doc_id_length"],
        device=config["experiment"]["device"],
    )
    retriever.set_doc_id_mapping(id_map)

    train_metrics = retriever.train(
        queries=train_queries,
        doc_ids=train_assigned_ids,
        epochs=gen_config["epochs"],
        batch_size=gen_config["batch_size"],
        learning_rate=gen_config["learning_rate"],
        warmup_ratio=gen_config["warmup_ratio"],
    )

    # 4. Retrieve
    t0 = time.perf_counter()
    results = retriever.retrieve(test_queries, k=100)
    retrieval_time = time.perf_counter() - t0
    latency_ms = (retrieval_time / max(len(test_queries), 1)) * 1000

    # 5. Evaluate
    query_ids = [f"q_{i}" for i in range(len(test_queries))]
    metrics = evaluator.evaluate(test_qrels, results, query_ids)

    # 6. Save
    retriever.save(str(output_dir))

    return ApproachResult(
        name=f"DSI ({doc_id_scheme})",
        approach_type="generative",
        metrics=metrics,
        latency_ms=latency_ms,
        index_size_mb=0.0,  # no separate index
        model_size_mb=get_model_size_mb(str(output_dir)),
        train_time_s=train_metrics["train_time_s"],
        extra={
            "model": gen_config["model_name"],
            "doc_id_scheme": doc_id_scheme,
            "final_loss": train_metrics.get("final_loss"),
            "epochs": gen_config["epochs"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description="Run retrieval comparison experiment")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--smoke-test", action="store_true", help="Run with tiny subset")
    parser.add_argument("--skip-npu", action="store_true", help="Skip NPU benchmark")
    parser.add_argument("--data-dir", type=str, default=None, help="Pre-downloaded data dir")
    args = parser.parse_args()

    config = load_config(args.config, smoke_test=args.smoke_test)
    set_seed(config["experiment"]["seed"])

    output_dir = config["experiment"]["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save config snapshot
    with open(Path(output_dir) / "config_snapshot.yaml", "w") as f:
        yaml.dump(config, f)

    # ── Load Data ────────────────────────────────────────────
    if args.data_dir and Path(args.data_dir).exists():
        logger.info(f"Loading pre-downloaded data from {args.data_dir}")
        train_split = load_saved_dataset(args.data_dir, "train")
        dev_split = load_saved_dataset(args.data_dir, "dev")
        test_split = load_saved_dataset(args.data_dir, "test")
    else:
        logger.info("Downloading dataset...")
        examples = load_nq_subset(
            subset_size=config["dataset"]["subset_size"],
            cache_dir=config["dataset"]["cache_dir"],
            seed=config["experiment"]["seed"],
        )
        train_split, dev_split, test_split = split_dataset(
            examples,
            train_ratio=config["dataset"]["train_ratio"],
            dev_ratio=config["dataset"]["dev_ratio"],
            test_ratio=config["dataset"]["test_ratio"],
        )

    corpus = train_split.corpus
    train_queries = train_split.queries
    train_passages = [corpus[did] for did in train_split.doc_ids]
    train_doc_ids = train_split.doc_ids
    test_queries = test_split.queries
    test_qrels = test_split.qrels

    logger.info(f"Corpus: {len(corpus)} docs, Train: {len(train_queries)}, Test: {len(test_queries)}")

    evaluator = Evaluator(metrics=config["evaluation"]["metrics"])
    all_results: list[ApproachResult] = []

    # ── Pipeline A: Embedding (pretrained) ────────────────────
    try:
        result_a = run_embedding_pretrained(
            config, corpus, test_queries, test_qrels, evaluator,
        )
        all_results.append(result_a)
        logger.info(f"Pipeline A done: {result_a.metrics}")
    except Exception as e:
        logger.error(f"Pipeline A failed: {e}", exc_info=True)

    # ── Pipeline B: Embedding (fine-tuned) ────────────────────
    try:
        result_b = run_embedding_finetuned(
            config, corpus, train_queries, train_passages,
            test_queries, test_qrels, evaluator,
        )
        all_results.append(result_b)
        logger.info(f"Pipeline B done: {result_b.metrics}")
    except Exception as e:
        logger.error(f"Pipeline B failed: {e}", exc_info=True)

    # ── Get corpus embeddings for semantic IDs ────────────────
    corpus_embeddings = None
    if "semantic" in config["generative"].get("doc_id_schemes", []):
        logger.info("Computing corpus embeddings for semantic doc ID assignment...")
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(
            config["embedding"]["pretrained"]["model_name"],
            device=config["experiment"]["device"],
        )
        corpus_texts = [corpus[did] for did in corpus.keys()]
        corpus_embeddings = encoder.encode(
            corpus_texts, show_progress_bar=True, convert_to_numpy=True,
        )

    # ── Pipeline C/D: Generative (DSI) ────────────────────────
    for scheme in config["generative"].get("doc_id_schemes", ["atomic"]):
        try:
            result = run_generative_dsi(
                config, corpus, train_queries, train_doc_ids,
                test_queries, test_qrels, evaluator,
                doc_id_scheme=scheme,
                corpus_embeddings=corpus_embeddings,
            )
            all_results.append(result)
            logger.info(f"Pipeline DSI ({scheme}) done: {result.metrics}")
        except Exception as e:
            logger.error(f"Pipeline DSI ({scheme}) failed: {e}", exc_info=True)

    # ── Comparison ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70 + "\n")

    table = compare_results(all_results)
    print(table)

    save_results(all_results, output_dir)

    # ── NPU Benchmark (optional) ─────────────────────────────
    if not args.skip_npu and config.get("npu", {}).get("enabled", False):
        try:
            from src.npu.exporter import check_npu_available, run_npu_benchmark

            if check_npu_available():
                logger.info("Running NPU benchmark...")
                # Find the model paths
                dpr_path = str(Path(output_dir) / "embedding_finetuned" / "model")
                dsi_path = str(Path(output_dir) / "dsi_atomic" / "model")

                if Path(dpr_path).exists() and Path(dsi_path).exists():
                    test_passages = [corpus[did] for did in list(corpus.keys())[:100]]
                    npu_results = run_npu_benchmark(
                        dpr_model_path=dpr_path,
                        dsi_model_path=dsi_path,
                        test_queries=test_queries[:config["npu"]["benchmark_queries"]],
                        test_passages=test_passages,
                        output_dir=output_dir,
                        quantization=config["npu"]["quantization"],
                    )

                    print("\n" + "=" * 70)
                    print("NPU BENCHMARK RESULTS")
                    print("=" * 70)
                    print(json.dumps(npu_results, indent=2))
                else:
                    logger.warning("Model paths not found — skipping NPU benchmark")
            else:
                logger.info("NPU not available — skipping benchmark")
        except Exception as e:
            logger.error(f"NPU benchmark failed: {e}", exc_info=True)

    logger.info(f"All results saved to {output_dir}/")
    print(f"\nResults saved to: {output_dir}/")


if __name__ == "__main__":
    main()
