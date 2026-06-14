#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.data.top_regression_truth import TARGET_FIELDS, mttbar_from_physical_np


TRUTH_FIELDS = (
    "truth_top_px",
    "truth_top_py",
    "truth_top_pz",
    "truth_top_E",
    "truth_top_m",
    "truth_antitop_px",
    "truth_antitop_py",
    "truth_antitop_pz",
    "truth_antitop_E",
    "truth_antitop_m",
    "truth_mttbar",
    "truth_ttbar_px",
    "truth_ttbar_py",
    "truth_ttbar_pz",
    "truth_ttbar_E",
    "truth_ttbar_pt",
    "truth_ttbar_y",
    "truth_ttbar_phi",
    "truth_log_mttbar",
    "truth_mttbar_bin",
)


def main() -> None:
    args = parse_args()
    with h5py.File(args.h5, "r") as h5_file:
        print(f"h5: {args.h5}")
        print(f"top-level groups: {sorted(h5_file.keys())}")
        for path in ("/INPUTS/GLOBAL", "/TARGETS/TOP", "/TARGETS/TRUTH", "/TARGETS/TRUTH_EXTRAS"):
            if path in h5_file:
                ds = h5_file[path]
                print(f"{path}: shape={ds.shape} dtype={ds.dtype} fields={list(ds.dtype.names or ())}")
            else:
                print(f"{path}: missing")

        if "/TARGETS/TOP" not in h5_file:
            raise SystemExit("/TARGETS/TOP is missing")
        top_ds = h5_file["/TARGETS/TOP"]
        n = min(int(args.max_events), int(top_ds.shape[0])) if args.max_events else int(top_ds.shape[0])
        if n <= 0:
            raise SystemExit("No events to validate.")

        mtt_values = []
        truth_mtt_values = []
        log_diffs = []
        truth_ds = h5_file["/TARGETS/TRUTH"] if "/TARGETS/TRUTH" in h5_file else None
        finite_counts = {field: [0, 0] for field in TRUTH_FIELDS}
        bin_counts: dict[int, int] = {}

        for start in range(0, n, int(args.chunk_size)):
            stop = min(start + int(args.chunk_size), n)
            physical = np.stack([np.asarray(top_ds[field][start:stop], dtype=np.float32) for field in TARGET_FIELDS], axis=1)
            mtt = mttbar_from_physical_np(physical)
            mtt_values.append(mtt)
            if truth_ds is not None:
                truth_mtt = np.asarray(truth_ds["truth_mttbar"][start:stop], dtype=np.float32)
                truth_mtt_values.append(truth_mtt)
                log_stored = np.asarray(truth_ds["truth_log_mttbar"][start:stop], dtype=np.float32)
                log_diffs.append(log_stored - np.log(np.maximum(truth_mtt, 1.0e-6)))
                bins = np.asarray(truth_ds["truth_mttbar_bin"][start:stop], dtype=np.int64)
                for value in bins:
                    bin_counts[int(value)] = bin_counts.get(int(value), 0) + 1
                for field in TRUTH_FIELDS:
                    if field not in (truth_ds.dtype.names or ()):
                        continue
                    arr = np.asarray(truth_ds[field][start:stop])
                    finite_counts[field][0] += int(np.isfinite(arr).sum())
                    finite_counts[field][1] += int(arr.size)

        mtt_all = np.concatenate(mtt_values)
        print_stats("computed_mttbar", mtt_all)
        print(f"computed_mttbar quantiles p50/p90/p99: {np.quantile(mtt_all, [0.5, 0.9, 0.99]).tolist()}")
        print(
            "computed_mttbar threshold fractions gt1/1.5/2 TeV: "
            f"{float(np.mean(mtt_all > 1000.0)):.6f} "
            f"{float(np.mean(mtt_all > 1500.0)):.6f} "
            f"{float(np.mean(mtt_all > 2000.0)):.6f}"
        )
        if truth_mtt_values:
            truth_mtt_all = np.concatenate(truth_mtt_values)
            delta = truth_mtt_all - mtt_all
            print_stats("stored_truth_mttbar", truth_mtt_all)
            print_stats("stored_minus_computed_mttbar", delta)
            print_stats("truth_log_mttbar_minus_log", np.concatenate(log_diffs))
            print(f"truth_mttbar_bin counts: {dict(sorted(bin_counts.items()))}")
            for field, (finite, total) in finite_counts.items():
                if total:
                    print(f"{field}: finite_fraction={finite / total:.6f}")


def print_stats(name: str, values) -> None:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        print(f"{name}: no finite values")
        return
    print(
        f"{name}: n={finite.size} min={np.min(finite):.6g} max={np.max(finite):.6g} "
        f"mean={np.mean(finite):.6g} std={np.std(finite):.6g}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate TopRegression truth extras and mttbar consistency.")
    parser.add_argument("--h5", required=True, type=Path)
    parser.add_argument("--max-events", type=int, default=100000)
    parser.add_argument("--chunk-size", type=int, default=100000)
    return parser.parse_args()


if __name__ == "__main__":
    main()

