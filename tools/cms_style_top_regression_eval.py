#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_bins(text: str) -> list[float]:
    values = []
    for item in text.split(","):
        item = item.strip().lower()
        if item in {"inf", "+inf", ".inf", "infinity"}:
            values.append(float("inf"))
        else:
            values.append(float(item))
    if len(values) < 2:
        raise SystemExit("At least two bin edges are required.")
    return values


def _metric_block(pred: np.ndarray, truth: np.ndarray) -> dict[str, float | int]:
    valid = np.isfinite(pred) & np.isfinite(truth) & (truth > 0.0)
    if not valid.any():
        return {"n": 0, "bias": float("nan"), "rmse": float("nan"), "response_bias": float("nan"), "response_rmse": float("nan")}
    residual = pred[valid] - truth[valid]
    response = pred[valid] / truth[valid] - 1.0
    return {
        "n": int(valid.sum()),
        "bias": float(np.mean(residual)),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "response_bias": float(np.mean(response)),
        "response_rmse": float(np.sqrt(np.mean(response * response))),
    }


def evaluate(csv_path: Path, *, pred_col: str, truth_col: str, bins: list[float]) -> dict[str, object]:
    df = pd.read_csv(csv_path)
    missing = [name for name in (pred_col, truth_col) if name not in df.columns]
    if missing:
        raise SystemExit(f"Prediction CSV schema is incompatible; missing columns: {missing}")

    pred = df[pred_col].to_numpy(dtype=np.float64)
    truth = df[truth_col].to_numpy(dtype=np.float64)
    result: dict[str, object] = {
        "csv": str(csv_path),
        "pred_col": pred_col,
        "truth_col": truth_col,
        "inclusive_low_exclusive_high_bins": bins,
        "overall": _metric_block(pred, truth),
        "bins": {},
    }
    binned = result["bins"]
    for low, high in zip(bins[:-1], bins[1:]):
        if np.isinf(high):
            mask = truth >= low
            label = f"ge_{low:g}"
        else:
            mask = (truth >= low) & (truth < high)
            label = f"{low:g}_{high:g}"
        binned[label] = _metric_block(pred[mask], truth[mask])
    return result


def main() -> None:
    args = parse_args()
    result = evaluate(
        Path(args.csv),
        pred_col=args.pred_col,
        truth_col=args.truth_col,
        bins=_parse_bins(args.bins),
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CMS-style binned RMSE/bias evaluation for TopRegression predictions.")
    parser.add_argument("csv", help="Prediction CSV produced by TopRegression.py general.mode=predict.")
    parser.add_argument("--pred-col", default="pred_mttbar")
    parser.add_argument("--truth-col", default="truth_mttbar")
    parser.add_argument("--bins", default="250,400,600,800,1000,1500,inf")
    parser.add_argument("--output", help="Optional JSON output path.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
