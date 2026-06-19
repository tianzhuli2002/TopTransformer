#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.data.RegressionTargets import physical_array_to_training, training_array_to_physical
from src.data.top_regression_truth import mttbar_from_physical_np


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    physical = random_physical(rng, args.n_events, mass=args.fixed_mass, smear_mass=True)
    fixed_physical = random_physical(rng, args.n_events, mass=args.fixed_mass, smear_mass=False)

    if args.parameterisation != "all":
        fixed_mass = args.fixed_mass if args.fixed_top_mass else None
        compare_mass = True
        source = fixed_physical if fixed_mass is not None else physical
        print(f"=== {args.parameterisation} ===")
        check_roundtrip(source, args.parameterisation, fixed_top_mass=fixed_mass, compare_mass=compare_mass)
        return

    print("=== cartesian_logm 8D ===")
    check_roundtrip(physical, "cartesian_logm", fixed_top_mass=None, compare_mass=True)

    print("\n=== cartesian_logm fixed-mass 6D ===")
    check_roundtrip(fixed_physical, "cartesian_logm", fixed_top_mass=args.fixed_mass, compare_mass=True)

    print("\n=== ttbar_system 8D fixed-mass experimental ===")
    check_roundtrip(fixed_physical, "ttbar_system", fixed_top_mass=args.fixed_mass, compare_mass=True, loose=True)

    print("\n=== ttbar_system_logdelta_s2 8D variable-mass ===")
    check_roundtrip(physical, "ttbar_system_logdelta_s2", fixed_top_mass=None, compare_mass=True)


def random_physical(rng: np.random.Generator, n: int, *, mass: float, smear_mass: bool) -> np.ndarray:
    top_pt = rng.uniform(30.0, 900.0, size=n)
    at_pt = rng.uniform(30.0, 900.0, size=n)
    top_eta = rng.uniform(-2.4, 2.4, size=n)
    at_eta = rng.uniform(-2.4, 2.4, size=n)
    top_phi = rng.uniform(-np.pi, np.pi, size=n)
    at_phi = rng.uniform(-np.pi, np.pi, size=n)
    if smear_mass:
        top_m = rng.normal(mass, 2.0, size=n)
        at_m = rng.normal(mass, 2.0, size=n)
    else:
        top_m = np.full(n, mass)
        at_m = np.full(n, mass)
    return np.stack([top_pt, top_eta, top_phi, top_m, at_pt, at_eta, at_phi, at_m], axis=1).astype(np.float32)


def check_roundtrip(
    physical: np.ndarray,
    parameterisation: str,
    *,
    fixed_top_mass: float | None,
    compare_mass: bool,
    loose: bool = False,
) -> None:
    training = physical_array_to_training(physical, parameterisation, fixed_top_mass=fixed_top_mass)
    restored = training_array_to_physical(training, parameterisation, fixed_top_mass=fixed_top_mass)
    cols = np.arange(8) if compare_mass else np.asarray([0, 1, 2, 4, 5, 6])
    abs_err = np.abs(restored[:, cols] - physical[:, cols])
    mtt_in = mttbar_from_physical_np(physical)
    mtt_out = mttbar_from_physical_np(restored)
    rel_mtt = np.abs(mtt_out - mtt_in) / np.maximum(mtt_in, 1.0e-6)
    print(f"training_shape={training.shape} restored_shape={restored.shape}")
    print(f"max_abs_component_error={float(np.max(abs_err)):.6g}")
    print(f"mean_abs_component_error={float(np.mean(abs_err)):.6g}")
    print(f"max_rel_mttbar_error={float(np.max(rel_mtt)):.6g}")
    print(f"mean_rel_mttbar_error={float(np.mean(rel_mtt)):.6g}")
    limit = 5.0e-3 if loose else 1.0e-4
    if not np.isfinite(training).all() or not np.isfinite(restored).all():
        raise SystemExit(f"{parameterisation}: non-finite transform output")
    if float(np.mean(rel_mtt)) > limit:
        raise SystemExit(f"{parameterisation}: mean relative mttbar error exceeds {limit}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate TopRegression target transforms.")
    parser.add_argument("--n-events", type=int, default=10000)
    parser.add_argument("--fixed-mass", type=float, default=172.5)
    parser.add_argument("--fixed-top-mass", action="store_true")
    parser.add_argument(
        "--parameterisation",
        default="all",
        choices=["all", "cartesian_logm", "ttbar_system", "ttbar_system_logdelta_s2", "ttbar_system_cms_zmf"],
        help="Target basis to validate. Default validates the established regression bases.",
    )
    parser.add_argument("--seed", type=int, default=12345)
    return parser.parse_args()


if __name__ == "__main__":
    main()
