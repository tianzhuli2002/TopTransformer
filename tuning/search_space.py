from __future__ import annotations

from typing import Any
import math


def suggest_params(trial, search_space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in search_space.items():
        kind = str(spec.get("type", "")).lower()
        if kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
        elif kind == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]), step=int(spec.get("step", 1)))
        elif kind == "float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), step=spec.get("step", None))
        elif kind == "log_float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=True)
        elif kind == "bool":
            params[name] = trial.suggest_categorical(name, [False, True])
        else:
            raise ValueError(f"Unsupported search-space type for {name}: {kind!r}")
    _validate_constraints(params)
    return params


def _validate_constraints(params: dict[str, Any]) -> None:
    d_model = params.get("model.d_model")
    nhead = params.get("model.nhead", 4)
    if d_model is not None and nhead is not None and int(d_model) % int(nhead) != 0:
        raise ValueError(f"Invalid architecture: model.d_model={d_model} is not divisible by model.nhead={nhead}")


def hydra_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isinf(value):
            return ".inf" if value > 0 else "-.inf"
        return repr(float(value))
    if isinstance(value, list):
        return "[" + ",".join(hydra_value(item) for item in value) + "]"
    if isinstance(value, tuple):
        return "[" + ",".join(hydra_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{hydra_value(item)}" for key, item in value.items()) + "}"
    return str(value)


def overrides_from_mapping(mapping: dict[str, Any]) -> list[str]:
    return [f"{key}={hydra_value(value)}" for key, value in mapping.items()]
