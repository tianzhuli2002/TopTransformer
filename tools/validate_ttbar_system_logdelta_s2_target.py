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

from src.data.RegressionTargets import physical_array_to_training, training_array_to_physical
from src.data.top_regression_truth import mttbar_from_physical_np
from src.physics.ttbar_system_basis import s2_logmap_decode


TARGET_FIELDS = (
    "top_pt",
    "top_eta",
    "top_phi",
    "top_m",
    "antitop_pt",
    "antitop_eta",
    "antitop_phi",
    "antitop_m",
)


def _angle_abs_diff(a, b):
    return np.abs(np.arctan2(np.sin(a - b), np.cos(a - b)))


def main() -> None:
    args = parse_args()
    with h5py.File(args.h5, "r") as h5_file:
        if args.target_path not in h5_file:
            raise SystemExit(f"Missing target path {args.target_path} in {args.h5}")
        ds = h5_file[args.target_path]
        missing = [field for field in TARGET_FIELDS if field not in (ds.dtype.names or ())]
        if missing:
            raise SystemExit(f"Missing target fields in {args.target_path}: {missing}")
        stop = min(int(args.n_events), len(ds))
        physical = np.stack([np.asarray(ds[field][:stop], dtype=np.float32) for field in TARGET_FIELDS], axis=1)

    training = physical_array_to_training(physical, "ttbar_system_logdelta_s2", eps=args.eps)
    restored = training_array_to_physical(training, "ttbar_system_logdelta_s2", eps=args.eps)
    mtt_in = mttbar_from_physical_np(physical, eps=args.eps)
    mtt_out = mttbar_from_physical_np(restored, eps=args.eps)
    direction = np.asarray(s2_logmap_decode(training[:, 6:8], eps=args.eps), dtype=np.float64)
    direction_norm = np.linalg.norm(direction, axis=1)

    rel = lambda out, ref: np.abs(out - ref) / np.maximum(np.abs(ref), args.eps)
    checks = {
        "training_finite": bool(np.isfinite(training).all()),
        "restored_finite": bool(np.isfinite(restored).all()),
        "direction_norm_max_abs_err": float(np.max(np.abs(direction_norm - 1.0))),
        "mttbar_max_rel_err": float(np.max(rel(mtt_out, mtt_in))),
        "mttbar_mean_rel_err": float(np.mean(rel(mtt_out, mtt_in))),
        "top_mass_max_rel_err": float(np.max(rel(restored[:, 3], physical[:, 3]))),
        "antitop_mass_max_rel_err": float(np.max(rel(restored[:, 7], physical[:, 7]))),
        "top_pt_max_rel_err": float(np.max(rel(restored[:, 0], physical[:, 0]))),
        "antitop_pt_max_rel_err": float(np.max(rel(restored[:, 4], physical[:, 4]))),
        "top_eta_max_abs_err": float(np.max(np.abs(restored[:, 1] - physical[:, 1]))),
        "antitop_eta_max_abs_err": float(np.max(np.abs(restored[:, 5] - physical[:, 5]))),
        "top_phi_max_abs_err": float(np.max(_angle_abs_diff(restored[:, 2], physical[:, 2]))),
        "antitop_phi_max_abs_err": float(np.max(_angle_abs_diff(restored[:, 6], physical[:, 6]))),
    }
    threshold_margin = mtt_out - restored[:, 3] - restored[:, 7]
    checks["threshold_min_margin"] = float(np.min(threshold_margin))

    for key, value in checks.items():
        print(f"{key}: {value}")

    if not checks["training_finite"] or not checks["restored_finite"]:
        raise SystemExit("Non-finite values found in round-trip.")
    if checks["direction_norm_max_abs_err"] > 1.0e-5:
        raise SystemExit("Decoded S2 direction norm check failed.")
    if checks["mttbar_mean_rel_err"] > args.mean_rel_tol:
        raise SystemExit("Mean mttbar relative error check failed.")
    if checks["top_mass_max_rel_err"] > args.max_rel_tol or checks["antitop_mass_max_rel_err"] > args.max_rel_tol:
        raise SystemExit("Top/antitop mass relative error check failed.")
    if checks["threshold_min_margin"] < -args.threshold_tol:
        raise SystemExit("Decoded vectors violate mttbar >= mtop + mantitop.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate bounded ttbar_system_logdelta_s2 H5 target round-trip.")
    parser.add_argument(
        "--h5",
        default="/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformerH5s/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5",
    )
    parser.add_argument("--target-path", default="/TARGETS/TOP")
    parser.add_argument("--n-events", type=int, default=2048)
    parser.add_argument("--eps", type=float, default=1.0e-6)
    parser.add_argument("--mean-rel-tol", type=float, default=1.0e-5)
    parser.add_argument("--max-rel-tol", type=float, default=1.0e-3)
    parser.add_argument("--threshold-tol", type=float, default=1.0e-4)
    return parser.parse_args()


if __name__ == "__main__":
    main()
