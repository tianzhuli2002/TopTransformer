#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COMPONENTS = [
    ("top_pt", ("pred_top_pt",), "truth_top_pt"),
    ("top_eta", ("pred_top_eta", "pred_top_eta_phys"), "truth_top_eta"),
    ("top_phi", ("pred_top_phi",), "truth_top_phi"),
    ("top_m", ("pred_top_m",), "truth_top_m"),
    ("antitop_pt", ("pred_antitop_pt",), "truth_antitop_pt"),
    ("antitop_eta", ("pred_antitop_eta", "pred_antitop_eta_phys"), "truth_antitop_eta"),
    ("antitop_phi", ("pred_antitop_phi",), "truth_antitop_phi"),
    ("antitop_m", ("pred_antitop_m",), "truth_antitop_m"),
    ("mttbar", ("pred_mttbar",), "truth_mttbar"),
]


def _angle_residual(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(pred - truth), np.cos(pred - truth))


def _metrics(pred: np.ndarray, truth: np.ndarray, *, angular: bool = False) -> dict[str, float | int]:
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(truth)
    if not valid.any():
        return {"n": 0, "bias": float("nan"), "mae": float("nan"), "rmse": float("nan")}
    residual = _angle_residual(pred[valid], truth[valid]) if angular else pred[valid] - truth[valid]
    return {
        "n": int(valid.sum()),
        "bias": float(np.mean(residual)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
    }


def summarize(csv_path: Path) -> dict[str, object]:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise SystemExit(f"Prediction CSV is empty: {csv_path}")
    missing = [truth for _, _, truth in COMPONENTS if truth not in df.columns]
    missing += [
        "/".join(pred_options)
        for _, pred_options, truth in COMPONENTS
        if truth in df.columns and not any(pred in df.columns for pred in pred_options)
    ]
    if missing:
        raise SystemExit(f"Prediction CSV schema is incompatible; missing columns: {sorted(set(missing))}")

    summary: dict[str, object] = {
        "csv": str(csv_path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "metrics": {},
    }
    metrics = summary["metrics"]
    for name, pred_options, truth_col in COMPONENTS:
        pred_col = next(pred for pred in pred_options if pred in df.columns)
        metrics[name] = _metrics(df[pred_col].to_numpy(), df[truth_col].to_numpy(), angular=name.endswith("_phi"))

    for pred_col in (
        "pred_mttbar_component_central",
        "pred_mttbar_sample_mean",
        "pred_mttbar_sample_median",
        "pred_mttbar_sample_trimmed_mean",
        "pred_mttbar_q50",
        "pred_aux_mttbar",
    ):
        if pred_col in df.columns and "truth_mttbar" in df.columns:
            metrics[pred_col] = _metrics(df[pred_col].to_numpy(), df["truth_mttbar"].to_numpy())

    return summary


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    summary = summarize(csv_path)
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize TopRegression prediction CSV metrics.")
    parser.add_argument("csv", help="Prediction CSV produced by TopRegression.py general.mode=predict.")
    parser.add_argument("--output", help="Optional JSON output path.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
