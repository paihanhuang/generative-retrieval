#!/usr/bin/env python3
"""Download and prepare the NQ-10K dataset subset.

Usage:
    python scripts/download_data.py [--subset-size 10000] [--output-dir data/nq10k]
"""

import argparse
import logging
import sys

# Add project root to path
sys.path.insert(0, ".")

from src.data.loader import load_nq_subset, split_dataset, save_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Download and prepare NQ subset")
    parser.add_argument("--subset-size", type=int, default=10000)
    parser.add_argument("--output-dir", type=str, default="data/nq10k")
    parser.add_argument("--cache-dir", type=str, default="data/cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    logger.info(f"Downloading NQ subset (size={args.subset_size})")

    # Load and preprocess
    examples = load_nq_subset(
        subset_size=args.subset_size,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )

    # Split
    train, dev, test = split_dataset(
        examples,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
    )

    # Save
    save_dataset(train, args.output_dir, "train")
    save_dataset(dev, args.output_dir, "dev")
    save_dataset(test, args.output_dir, "test")

    logger.info(f"Dataset saved to {args.output_dir}")
    logger.info(f"  Train: {len(train.examples)} examples")
    logger.info(f"  Dev:   {len(dev.examples)} examples")
    logger.info(f"  Test:  {len(test.examples)} examples")
    logger.info(f"  Corpus: {len(train.corpus)} unique passages")


if __name__ == "__main__":
    main()
