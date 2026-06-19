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
    # Shape-summary outputs. Final stable Optuna names include:
    # shape_pred_mttbar_q50_global_response, shape_pred_mttbar_sample_mean_response_bin_gt_1500,
    # shape_q50_truth_gt_1500_to_pred_1000_1500_frac, shape_q50_spectrum_ratio_gt_1500,
    # shape_cms_mttbar_rmse_bin_gt_1500, shape_cms_ttbar_pt_rmse_global, and related names.
    "estimator_global_summary.csv",
    "binned_response_summary.csv",
    "tail_summary.csv",
    "spectrum_count_ratios_q50.csv",
    "pred_bin_composition_q50.csv",
    "migration_matrix_q50_counts.csv",
    "migration_matrix_q50_row_norm.csv",
    "migration_matrix_q50_col_norm.csv",
    "cms_style_rmse_bias_summary.csv",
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
    if name == "estimator_global_summary.csv":
        return _shape_estimator_global(rows)
    if name == "binned_response_summary.csv":
        return _shape_binned_response(rows)
    if name == "tail_summary.csv":
        return _shape_tail_summary(rows)
    if name == "spectrum_count_ratios_q50.csv":
        return _shape_spectrum_ratios(rows)
    if name == "pred_bin_composition_q50.csv":
        return _shape_pred_bin_composition(rows)
    if name.startswith("migration_matrix_q50_"):
        return _shape_migration_matrix(rows, name)
    if name == "cms_style_rmse_bias_summary.csv":
        return _shape_cms_summary(rows)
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


def _shape_estimator_global(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        estimator = _estimator_token(_first_present(row, ("estimator", "pred_col", "prediction", "name")))
        observable = _clean_token(_first_present(row, ("observable", "quantity", "target", "truth_col")) or "mttbar")
        if not estimator:
            continue
        for metric in ("response", "bias", "mae", "rmse"):
            value = _first_present(row, (metric, f"global_{metric}", f"{metric}_mean"))
            if value is not None:
                out[f"shape_pred_{observable}_{estimator}_global_{metric}"] = value
    return out


def _shape_binned_response(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        estimator = _estimator_token(_first_present(row, ("estimator", "pred_col", "prediction", "name")))
        observable = _clean_token(_first_present(row, ("observable", "quantity", "target", "truth_col")) or "mttbar")
        label = _normalise_bin_label(_first_present(row, ("bin", "truth_bin", "label", "bin_label")))
        if not estimator or not label:
            continue
        response = _first_present(row, ("response", "response_mean", "mean_response"))
        if response is not None:
            out[f"shape_pred_{observable}_{estimator}_response_bin_{label}"] = response
    return out


def _shape_tail_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        estimator = _estimator_token(_first_present(row, ("estimator", "pred_col", "prediction", "name")) or "q50")
        threshold = _threshold_token(_first_present(row, ("threshold", "cut", "mttbar_threshold")))
        if not threshold:
            continue
        truth = _first_present(row, ("truth_frac", "truth_fraction", "frac_truth", "truth"))
        pred = _first_present(row, ("pred_frac", "pred_fraction", "frac_pred", "pred"))
        if truth is not None:
            out[f"shape_{estimator}_truth_gt_{threshold}_frac"] = truth
        if pred is not None:
            out[f"shape_{estimator}_pred_gt_{threshold}_frac"] = pred
    return out


def _shape_spectrum_ratios(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        label = _normalise_bin_label(_first_present(row, ("bin", "truth_bin", "label", "bin_label")))
        ratio = _first_present(row, ("ratio", "pred_over_truth", "count_ratio", "pred_truth_ratio"))
        if label and ratio is not None:
            out[f"shape_q50_spectrum_ratio_{label}"] = ratio
    return out


def _shape_pred_bin_composition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        pred_label = _normalise_bin_label(_first_present(row, ("pred_bin", "prediction_bin", "bin", "label")))
        truth_label = _normalise_bin_label(_first_present(row, ("truth_bin", "source_truth_bin", "component")))
        frac = _first_present(row, ("frac", "fraction", "row_fraction", "col_fraction"))
        if pred_label and truth_label and frac is not None:
            out[f"shape_q50_pred_{pred_label}_from_truth_{truth_label}_frac"] = frac
    return out


def _shape_migration_matrix(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "row_norm" in name:
        prefix = "truth"
    elif "col_norm" in name:
        prefix = "pred"
    else:
        prefix = "count"
    for row in rows:
        truth_label = _normalise_bin_label(_first_present(row, ("truth_bin", "bin", "row", "")))
        if not truth_label:
            continue
        for key, value in row.items():
            pred_label = _normalise_bin_label(key)
            if not pred_label or pred_label == truth_label:
                continue
            if prefix == "truth":
                out[f"shape_q50_truth_{truth_label}_to_pred_{pred_label}_frac"] = value
            elif prefix == "pred":
                out[f"shape_q50_pred_{pred_label}_from_truth_{truth_label}_frac"] = value
            else:
                out[f"shape_q50_migration_count_truth_{truth_label}_pred_{pred_label}"] = value
    return out


def _shape_cms_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in rows:
        observable = _clean_token(_first_present(row, ("observable", "quantity", "truth_col")) or "mttbar")
        label = _normalise_bin_label(_first_present(row, ("bin", "truth_bin", "label", "bin_label")) or "global")
        for metric in ("rmse", "bias"):
            value = _first_present(row, (metric, f"{metric}_mean"))
            if value is None:
                continue
            if label == "global":
                out[f"shape_cms_{observable}_{metric}_global"] = value
            else:
                out[f"shape_cms_{observable}_{metric}_bin_{label}"] = value
    return out


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    lower = {str(key).strip().lower(): value for key, value in row.items()}
    for key in keys:
        if key in row and row[key] not in {None, ""}:
            return row[key]
        value = lower.get(str(key).strip().lower())
        if value not in {None, ""}:
            return value
    return None


def _clean_token(value: Any) -> str:
    text = str(value or "").strip()
    for prefix in ("pred_", "truth_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text.replace("sample_mean", "sample_mean").replace("sample_median", "q50").replace("q50", "q50")


def _estimator_token(value: Any) -> str:
    text = _clean_token(value)
    for prefix in ("mttbar_", "top_", "ttbar_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    aliases = {
        "sample_median": "q50",
        "median": "q50",
        "component_central": "component_central",
        "mean": "sample_mean",
    }
    return aliases.get(text, text)


def _threshold_token(value: Any) -> str:
    if value is None:
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        text = str(value).lower().strip().replace("gev", "")
        match = __import__("re").search(r"(\d+(?:\.\d+)?)", text)
        return str(int(float(match.group(1)))) if match else ""


def _normalise_bin_label(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    if not text:
        return ""
    text = text.replace("[", "").replace(")", "").replace("(", "").replace("]", "")
    text = text.replace(",", "_").replace("-", "_").replace(" ", "_")
    text = text.replace(">=_", "gt_").replace(">=", "gt_").replace("ge_", "gt_").replace(">", "gt_")
    text = text.replace(".0", "")
    text = text.replace("__", "_").strip("_")
    if text in {"truth_bin", "pred_bin", "bin", "label", "row"}:
        return ""
    return text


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
