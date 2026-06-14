from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


SUMMARY_FILES = (
    "tuning_metrics.json",
    "metrics_summary.json",
    "regression_summary.csv",
    "flow_coverage_summary.csv",
    "flow_tail_summary.csv",
    "mttbar_binned_response_summary.csv",
    "mttbar_binned_response_compact_summary.json",
    "mttbar_pit_summary.csv",
    "resolution_summary.csv",
)


def read_trial_metrics(trial_dir: Path, extra_search_dirs: list[Path] | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    search_dirs = _candidate_dirs(trial_dir, extra_search_dirs or [])
    metrics: dict[str, float] = {}
    sources: dict[str, str] = {}
    warnings: list[str] = []

    for directory in search_dirs:
        for filename in SUMMARY_FILES:
            path = directory / filename
            if not path.exists():
                continue
            try:
                parsed = _read_summary(path)
            except Exception as exc:
                warnings.append(f"Failed to read {path}: {exc}")
                continue
            for key, value in parsed.items():
                numeric = _finite_float(value)
                if numeric is not None and key not in metrics:
                    metrics[key] = numeric
                    sources[key] = str(path)

    _derive_tail_metrics(metrics)
    _add_metric_aliases(metrics)
    return metrics, {"search_dirs": [str(p) for p in search_dirs], "sources": sources, "warnings": warnings}


def _candidate_dirs(trial_dir: Path, extra_search_dirs: list[Path]) -> list[Path]:
    candidates = [trial_dir, trial_dir / "run", trial_dir / "training_logs"]
    candidates.extend(extra_search_dirs)
    for root_name in ("run", "training_logs"):
        root = trial_dir / root_name
        if root.exists():
            candidates.extend([p for p in root.rglob("*") if p.is_dir()])
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen and path.exists():
            seen.add(resolved)
            ordered.append(path)
    return ordered


def _read_summary(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        return _flatten_json(json.loads(path.read_text()), prefix="")
    if path.suffix.lower() == ".csv":
        return _read_csv_summary(path)
    return {}


def _flatten_json(payload: Any, *, prefix: str) -> dict[str, Any]:
    if isinstance(payload, dict):
        out: dict[str, Any] = {}
        for key, value in payload.items():
            child_prefix = f"{prefix}_{key}" if prefix else str(key)
            out.update(_flatten_json(value, prefix=child_prefix))
        return out
    return {prefix: payload}


def _read_csv_summary(path: Path) -> dict[str, Any]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    name = path.name
    if name == "regression_summary.csv":
        return _rows_by_quantity(rows)
    if name == "resolution_summary.csv":
        return _rows_by_observable_estimator(rows)
    if name == "mttbar_binned_response_summary.csv":
        return _rows_by_mttbar_bin(rows)
    prefix = path.stem
    return {f"{prefix}_{key}": value for key, value in rows[0].items()}


def _rows_by_quantity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        quantity = str(row.get("quantity", "")).strip()
        if not quantity:
            continue
        for key, value in row.items():
            if key != "quantity":
                out[f"{quantity}_{key}"] = value
                out[f"val_{quantity}_{key}"] = value
    return out


def _rows_by_observable_estimator(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        observable = str(row.get("observable", "")).strip()
        estimator = str(row.get("estimator", "")).strip()
        if not observable or not estimator:
            continue
        for key, value in row.items():
            if key not in {"observable", "estimator"}:
                out[f"val_{observable}_{estimator}_{key}"] = value
    return out


def _rows_by_mttbar_bin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        label = str(row.get("bin", "")).strip()
        if not label:
            continue
        for key, value in row.items():
            if key != "bin":
                out[f"val_mttbar_{key}_bin_{label}"] = value
                out[f"mttbar_{key}_bin_{label}"] = value
    return out


def _derive_tail_metrics(metrics: dict[str, float]) -> None:
    pairs = [
        ("val_mttbar_sample_mean_response_bin_1000_1500", "val_mttbar_n_bin_1000_1500"),
        ("val_mttbar_sample_mean_response_bin_gt_1500", "val_mttbar_n_bin_gt_1500"),
        ("val_mttbar_sample_mean_response_mean_bin_1000_1500", "val_mttbar_n_bin_1000_1500"),
        ("val_mttbar_sample_mean_response_mean_bin_gt_1500", "val_mttbar_n_bin_gt_1500"),
    ]
    weighted_sum = 0.0
    weight_sum = 0.0
    for metric_key, n_key in pairs:
        value = metrics.get(metric_key)
        n = metrics.get(n_key)
        if value is not None and n is not None and n > 0:
            weighted_sum += value * n
            weight_sum += n
    if weight_sum > 0:
        metrics.setdefault("tail_gt_1TeV_response", weighted_sum / weight_sum)
        metrics.setdefault("val_mttbar_tail_gt_1TeV_response", weighted_sum / weight_sum)
    elif "val_mttbar_q50_response_bin_1000_1500" in metrics:
        tail_values = [metrics["val_mttbar_q50_response_bin_1000_1500"]]
        if "val_mttbar_q50_response_bin_gt_1500" in metrics:
            tail_values.append(metrics["val_mttbar_q50_response_bin_gt_1500"])
        metrics.setdefault("tail_gt_1TeV_response", sum(tail_values) / len(tail_values))
        metrics.setdefault("val_mttbar_tail_gt_1TeV_response", sum(tail_values) / len(tail_values))


def _add_metric_aliases(metrics: dict[str, float]) -> None:
    aliases = {
        "flow_coverage_summary_mttbar_pit_mean": "val_mttbar_truth_pit_mean",
        "flow_coverage_summary_mttbar_68_coverage": "val_mttbar_sample_68_coverage",
        "flow_coverage_summary_mttbar_90_coverage": "val_mttbar_sample_90_coverage",
        "flow_coverage_summary_mttbar_q50_mae": "val_mttbar_sample_median_mae",
        "flow_coverage_summary_mttbar_mae_central": "val_mttbar_sample_mean_mae",
        "flow_coverage_summary_mttbar_rmse_central": "val_mttbar_sample_mean_rmse",
        "mttbar_response_mean": "val_mttbar_sample_mean_response_mean",
        "mttbar_q50_response_mean": "val_mttbar_sample_q50_response_mean",
        "mttbar_mae": "val_mttbar_sample_mean_mae",
        "mttbar_rmse": "val_mttbar_sample_mean_rmse",
        "mttbar_q50_mae": "val_mttbar_sample_median_mae",
        "flow_tail_summary_truth_gt_1tev_frac": "val_mttbar_truth_gt_1tev_frac",
        "flow_tail_summary_truth_gt_1p5tev_frac": "val_mttbar_truth_gt_1p5tev_frac",
        "flow_tail_summary_truth_gt_2tev_frac": "val_mttbar_truth_gt_2tev_frac",
        "flow_tail_summary_sample_mean_gt_1tev_frac": "val_mttbar_sample_mean_gt_1tev_frac",
        "flow_tail_summary_sample_mean_gt_1p5tev_frac": "val_mttbar_sample_mean_gt_1p5tev_frac",
        "flow_tail_summary_sample_mean_gt_2tev_frac": "val_mttbar_sample_mean_gt_2tev_frac",
        "flow_tail_summary_raw_sample_gt_2tev_frac": "val_mttbar_raw_sample_gt_2tev_frac",
    }
    for source, target in aliases.items():
        if source in metrics:
            metrics.setdefault(target, metrics[source])
    for label in ("250_400", "400_600", "600_800", "800_1000", "1000_1500", "gt_1500"):
        mean_key = f"val_mttbar_sample_mean_response_mean_bin_{label}"
        mean_alias = f"val_mttbar_sample_mean_response_bin_{label}"
        q50_key = f"val_mttbar_q50_response_mean_bin_{label}"
        q50_alias = f"val_mttbar_q50_response_bin_{label}"
        if mean_key in metrics:
            metrics.setdefault(mean_alias, metrics[mean_key])
        if mean_alias in metrics:
            metrics.setdefault(mean_key, metrics[mean_alias])
        if q50_key in metrics:
            metrics.setdefault(q50_alias, metrics[q50_key])
        if q50_alias in metrics:
            metrics.setdefault(q50_key, metrics[q50_alias])


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None
