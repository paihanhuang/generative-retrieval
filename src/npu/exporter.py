"""OpenVINO export and NPU inference benchmarking.

Exports trained models to OpenVINO IR format and benchmarks
inference latency on NPU vs CPU.
"""

import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def check_npu_available() -> bool:
    """Check if Intel NPU is available."""
    try:
        import openvino as ov
        core = ov.Core()
        devices = core.available_devices
        available = "NPU" in devices
        logger.info(f"OpenVINO devices: {devices}, NPU available: {available}")
        return available
    except ImportError:
        logger.warning("OpenVINO not installed — NPU benchmarking disabled")
        return False


def export_sentence_transformer_to_ov(
    model_path: str,
    output_path: str,
    quantization: str = "int8",
) -> str:
    """Export a sentence-transformers model to OpenVINO IR format.

    Returns: path to exported model directory.
    """
    from optimum.intel import OVModelForFeatureExtraction

    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Exporting sentence-transformer from {model_path} to OpenVINO IR")

    ov_model = OVModelForFeatureExtraction.from_pretrained(
        model_path,
        export=True,
    )

    if quantization == "int8":
        from optimum.intel import OVQuantizer
        quantizer = OVQuantizer.from_pretrained(ov_model)
        quantizer.quantize(
            save_directory=str(out_dir),
            weights_only=True,
        )
        logger.info(f"Exported + quantized (INT8) to {out_dir}")
    else:
        ov_model.save_pretrained(str(out_dir))
        logger.info(f"Exported (FP32) to {out_dir}")

    return str(out_dir)


def export_t5_to_ov(
    model_path: str,
    output_path: str,
    quantization: str = "int8",
) -> str:
    """Export a T5 model to OpenVINO IR format.

    Returns: path to exported model directory.
    """
    from optimum.intel import OVModelForSeq2SeqLM

    out_dir = Path(output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Exporting T5 from {model_path} to OpenVINO IR")

    ov_model = OVModelForSeq2SeqLM.from_pretrained(
        model_path,
        export=True,
    )

    if quantization == "int8":
        from optimum.intel import OVQuantizer
        quantizer = OVQuantizer.from_pretrained(ov_model)
        quantizer.quantize(
            save_directory=str(out_dir),
            weights_only=True,
        )
        logger.info(f"Exported + quantized (INT8) to {out_dir}")
    else:
        ov_model.save_pretrained(str(out_dir))
        logger.info(f"Exported (FP32) to {out_dir}")

    return str(out_dir)


def benchmark_encoder_inference(
    model_path: str,
    texts: list[str],
    device: str = "NPU",
    batch_size: int = 32,
    warmup_runs: int = 3,
) -> dict:
    """Benchmark sentence encoder inference on a specific device.

    Returns: {"device": str, "mean_latency_ms": float, "throughput_qps": float}
    """
    from optimum.intel import OVModelForFeatureExtraction
    from transformers import AutoTokenizer

    logger.info(f"Benchmarking encoder on {device}: {len(texts)} texts")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = OVModelForFeatureExtraction.from_pretrained(model_path, device=device)

    # Warmup
    sample = tokenizer(
        texts[:batch_size], padding=True, truncation=True, max_length=128,
        return_tensors="pt",
    )
    for _ in range(warmup_runs):
        _ = model(**sample)

    # Timed run
    total_time = 0.0
    n_processed = 0

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts, padding=True, truncation=True, max_length=128,
            return_tensors="pt",
        )

        start = time.perf_counter()
        _ = model(**inputs)
        total_time += time.perf_counter() - start
        n_processed += len(batch_texts)

    mean_latency_ms = (total_time / max(n_processed, 1)) * 1000
    throughput_qps = n_processed / max(total_time, 1e-6)

    result = {
        "device": device,
        "mean_latency_ms": mean_latency_ms,
        "throughput_qps": throughput_qps,
        "n_texts": n_processed,
        "total_time_s": total_time,
    }

    logger.info(
        f"{device} encoder: {mean_latency_ms:.2f}ms/text, {throughput_qps:.1f} QPS"
    )
    return result


def benchmark_seq2seq_inference(
    model_path: str,
    queries: list[str],
    device: str = "NPU",
    max_length: int = 10,
    num_beams: int = 10,
    warmup_runs: int = 3,
) -> dict:
    """Benchmark T5 seq2seq inference on a specific device.

    Returns: {"device": str, "mean_latency_ms": float, "throughput_qps": float}
    """
    from optimum.intel import OVModelForSeq2SeqLM
    from transformers import AutoTokenizer

    logger.info(f"Benchmarking seq2seq on {device}: {len(queries)} queries")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = OVModelForSeq2SeqLM.from_pretrained(model_path, device=device)

    # Warmup
    sample = tokenizer(queries[0], return_tensors="pt", padding=True, truncation=True)
    for _ in range(warmup_runs):
        _ = model.generate(**sample, max_length=max_length, num_beams=min(num_beams, 5))

    # Timed run — one query at a time (beam search is inherently sequential)
    total_time = 0.0

    for query in queries:
        inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)

        start = time.perf_counter()
        _ = model.generate(**inputs, max_length=max_length, num_beams=num_beams)
        total_time += time.perf_counter() - start

    n_queries = len(queries)
    mean_latency_ms = (total_time / max(n_queries, 1)) * 1000
    throughput_qps = n_queries / max(total_time, 1e-6)

    result = {
        "device": device,
        "mean_latency_ms": mean_latency_ms,
        "throughput_qps": throughput_qps,
        "n_queries": n_queries,
        "total_time_s": total_time,
    }

    logger.info(
        f"{device} seq2seq: {mean_latency_ms:.2f}ms/query, {throughput_qps:.1f} QPS"
    )
    return result


def run_npu_benchmark(
    dpr_model_path: str,
    dsi_model_path: str,
    test_queries: list[str],
    test_passages: list[str],
    output_dir: str,
    quantization: str = "int8",
    max_queries: int = 1000,
) -> dict:
    """Run full NPU vs CPU benchmark for both approaches.

    Returns: {approach: {device: benchmark_result}}
    """
    out_dir = Path(output_dir) / "npu_benchmark"

    # Limit queries for benchmarking
    queries = test_queries[:max_queries]
    passages = test_passages[:max_queries]

    results = {}

    # 1. Export models
    dpr_ov_path = export_sentence_transformer_to_ov(
        dpr_model_path, str(out_dir / "dpr_ov"), quantization
    )
    dsi_ov_path = export_t5_to_ov(
        dsi_model_path, str(out_dir / "dsi_ov"), quantization
    )

    # 2. Benchmark DPR encoder
    for device in ["CPU", "NPU"]:
        try:
            result = benchmark_encoder_inference(
                dpr_ov_path, queries, device=device
            )
            results.setdefault("dpr", {})[device] = result
        except Exception as e:
            logger.error(f"DPR benchmark on {device} failed: {e}")
            results.setdefault("dpr", {})[device] = {"error": str(e)}

    # 3. Benchmark DSI seq2seq
    for device in ["CPU", "NPU"]:
        try:
            result = benchmark_seq2seq_inference(
                dsi_ov_path, queries, device=device, num_beams=10
            )
            results.setdefault("dsi", {})[device] = result
        except Exception as e:
            logger.error(f"DSI benchmark on {device} failed: {e}")
            results.setdefault("dsi", {})[device] = {"error": str(e)}

    # Save benchmark results
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results
