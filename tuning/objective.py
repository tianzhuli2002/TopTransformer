from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


DEFAULT_MISSING_METRIC_PENALTY = 1.0e6


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _resolve_metric(metrics: dict[str, Any], term: dict[str, Any]) -> tuple[str | None, float | None]:
    names = [term["metric"]] + list(term.get("fallback_metrics", []) or [])
    for name in names:
        value = _finite_float(metrics.get(name))
        if value is not None:
            return name, value
    return None, None


def _transform(value: float, term: dict[str, Any]) -> float:
    transform = str(term.get("transform", term.get("target", "identity"))).lower()
    if transform in {"identity", "minimize"}:
        return value
    target = float(term.get("target_value", 0.0))
    if transform == "abs_difference":
        return abs(value - target)
    if transform == "squared_difference":
        return (value - target) ** 2
    if transform == "relative_abs_difference":
        denom = abs(target) if target != 0 else 1.0
        return abs(value - target) / denom
    raise ValueError(f"Unsupported objective transform: {transform}")


def compute_objective(
    metrics: dict[str, Any],
    objective_cfg: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    hydra_overrides: list[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    penalty = float(objective_cfg.get("missing_metric_penalty", DEFAULT_MISSING_METRIC_PENALTY))
    missing_policy = str(objective_cfg.get("missing_metric_policy", "penalty")).lower()
    contributions: dict[str, dict[str, Any]] = {}
    missing_metrics: list[str] = []
    total = 0.0

    for term_name, term in (objective_cfg.get("terms") or {}).items():
        metric_name, value = _resolve_metric(metrics, term)
        weight = float(term.get("weight", 1.0))
        if value is None:
            missing_metrics.append(str(term.get("metric", term_name)))
            contribution = penalty * weight
            if missing_policy == "fail":
                raise KeyError(f"Missing required metric for objective term {term_name}: {term.get('metric')}")
            contributions[term_name] = {
                "metric": term.get("metric"),
                "value": None,
                "weight": weight,
                "transform": term.get("transform", term.get("target", "identity")),
                "contribution": contribution,
                "missing": True,
            }
        else:
            transformed = _transform(value, term)
            contribution = weight * transformed
            contributions[term_name] = {
                "metric": metric_name,
                "value": value,
                "weight": weight,
                "transform": term.get("transform", term.get("target", "identity")),
                "target_value": term.get("target_value", None),
                "transformed": transformed,
                "contribution": contribution,
                "missing": False,
            }
        total += contribution

    payload = {
        "objective": total,
        "direction": objective_cfg.get("direction", "minimize"),
        "term_contributions": contributions,
        "missing_metrics": missing_metrics,
        "raw_metrics": metrics,
        "trial_params": params or {},
        "hydra_overrides": hydra_overrides or [],
    }
    if output_path is not None:
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload

