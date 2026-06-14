#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.data.tail_sampler import build_tail_weighted_sampler, log_tail_sampler_diagnostics
from src.data.top_regression_truth import mttbar_bins, read_truth_mttbar_for_indices


DEFAULT_EDGES = [250.0, 600.0, 1000.0, 1500.0, float("inf")]
DEFAULT_FRACTIONS = [0.50, 0.25, 0.20, 0.05]


def main() -> None:
    args = parse_args()
    print("=== Synthetic sampler check ===")
    rng = np.random.default_rng(args.seed)
    synthetic = np.concatenate(
        [
            rng.normal(450.0, 60.0, size=50000),
            rng.normal(800.0, 80.0, size=15000),
            rng.normal(1200.0, 120.0, size=4000),
            rng.normal(1800.0, 180.0, size=1000),
        ]
    ).astype(np.float32)
    synthetic = np.clip(synthetic, 251.0, None)
    validate_values(synthetic, args)

    if args.h5 is not None:
        print("\n=== H5 sampler check ===")
        with h5py.File(args.h5, "r") as h5_file:
            n_events = int(h5_file["/INPUTS/JET"].shape[0])
            n = min(int(args.max_events), n_events)
            values = read_truth_mttbar_for_indices(
                h5_file,
                np.arange(n, dtype=np.int64),
                chunk_size=int(args.chunk_size),
            )
        validate_values(values, args)


def validate_values(values: np.ndarray, args: argparse.Namespace) -> None:
    sampler, diagnostics = build_tail_weighted_sampler(
        values,
        DEFAULT_EDGES,
        DEFAULT_FRACTIONS,
        float(args.natural_mixture_fraction),
        bool(args.replacement),
        int(args.seed),
        min_bin_count=1,
        num_samples=int(args.sample_count),
    )
    log_tail_sampler_diagnostics(diagnostics)
    labels = np.asarray(mttbar_bins(values, DEFAULT_EDGES), dtype=np.int64)
    natural = np.bincount(labels, minlength=len(DEFAULT_EDGES) - 1) / float(len(labels))
    sampled_idx = np.fromiter(iter(sampler), dtype=np.int64, count=int(args.sample_count))
    sampled_labels = labels[sampled_idx]
    sampled = np.bincount(sampled_labels, minlength=len(DEFAULT_EDGES) - 1) / float(sampled_idx.size)
    print(f"bin edges: {diagnostics.bin_edges}")
    print(f"bin counts: {diagnostics.counts}")
    print(
        "sample weight min/median/max: "
        f"{diagnostics.weight_min:.6g} / {diagnostics.weight_median:.6g} / {diagnostics.weight_max:.6g}"
    )
    print(f"natural fractions: {np.round(natural, 5).tolist()}")
    print(f"sampled fractions: {np.round(sampled, 5).tolist()}")
    print(f"expected fractions: {np.round(np.asarray(diagnostics.expected_sampled_fractions), 5).tolist()}")
    max_abs = float(np.max(np.abs(sampled - np.asarray(diagnostics.expected_sampled_fractions))))
    print(f"max_abs_fraction_difference={max_abs:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate TopRegression tail weighted sampler.")
    parser.add_argument("--h5", type=Path, default=None)
    parser.add_argument("--max-events", type=int, default=500000)
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--sample-count", type=int, default=200000)
    parser.add_argument("--natural-mixture-fraction", type=float, default=0.25)
    parser.add_argument("--replacement", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


if __name__ == "__main__":
    main()
