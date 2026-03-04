"""Side-by-side comparison of retrieval approaches."""

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ApproachResult:
    """Complete results for one retrieval approach."""
    name: str
    approach_type: str  # "embedding" or "generative"
    metrics: dict[str, float]
    latency_ms: float
    index_size_mb: float
    model_size_mb: float
    train_time_s: float | None
    peak_memory_mb: float | None = None
    extra: dict | None = None  # approach-specific info (doc_id_scheme, index_type, etc.)


def compare_results(results: list[ApproachResult]) -> str:
    """Generate a formatted comparison table from multiple approach results."""
    if not results:
        return "No results to compare."

    # Collect all metric names
    all_metrics = set()
    for r in results:
        all_metrics.update(r.metrics.keys())
    all_metrics = sorted(all_metrics)

    # Build table
    header = ["Metric"] + [r.name for r in results]
    col_widths = [max(len(h), 15) for h in header]

    lines = []
    lines.append(_format_row(header, col_widths))
    lines.append("-" * sum(w + 3 for w in col_widths))

    # Accuracy metrics
    for metric in all_metrics:
        row = [metric]
        for r in results:
            val = r.metrics.get(metric, None)
            row.append(f"{val:.4f}" if val is not None else "N/A")
        lines.append(_format_row(row, col_widths))

    lines.append("-" * sum(w + 3 for w in col_widths))

    # Profiling metrics
    profiling_rows = [
        ("Latency (ms/q)", [f"{r.latency_ms:.1f}" for r in results]),
        ("Index size (MB)", [f"{r.index_size_mb:.1f}" for r in results]),
        ("Model size (MB)", [f"{r.model_size_mb:.1f}" for r in results]),
        ("Train time (s)", [
            f"{r.train_time_s:.1f}" if r.train_time_s else "N/A" for r in results
        ]),
    ]

    for label, values in profiling_rows:
        row = [label] + values
        lines.append(_format_row(row, col_widths))

    return "\n".join(lines)


def _format_row(values: list[str], widths: list[int]) -> str:
    return " | ".join(v.ljust(w) for v, w in zip(values, widths))


def save_results(results: list[ApproachResult], output_dir: str) -> None:
    """Save comparison results as JSON."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = [asdict(r) for r in results]
    with open(out_dir / "comparison.json", "w") as f:
        json.dump(data, f, indent=2)

    # Also save the formatted table
    table = compare_results(results)
    with open(out_dir / "comparison_table.txt", "w") as f:
        f.write(table)

    logger.info(f"Saved comparison to {out_dir}")


def load_results(output_dir: str) -> list[ApproachResult]:
    """Load previously saved results."""
    with open(Path(output_dir) / "comparison.json") as f:
        data = json.load(f)
    return [ApproachResult(**d) for d in data]
