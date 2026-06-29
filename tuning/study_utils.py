from __future__ import annotations

import csv
import json
import os
import stat
from pathlib import Path
from typing import Any

import yaml

from tuning.search_space import hydra_value, overrides_from_mapping

DEFAULT_PYTHON = "/home/leet/miniforge3/envs/TopTransformer/bin/python"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        payload = yaml.safe_load(handle)
    return payload or {}


def write_yaml(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def build_fixed_overrides(cfg: dict[str, Any], args: Any, trial_dir: Path, trial_number: int, *, for_best: bool = False) -> dict[str, Any]:
    base = cfg.get("base", {})
    data = cfg.get("data", {})
    resources = cfg.get("resources", {})
    trial_cfg = cfg.get("trial", {})
    fixed: dict[str, Any] = dict(cfg.get("fixed_overrides", {}) or {})

    experiment_prefix = base.get("experiment_prefix", "Optuna_TopFlow")
    fixed["hydra.job.chdir"] = False
    fixed["outputs.run_dir"] = str(trial_dir / "run") if not for_best else cfg.get("export", {}).get("run_dir", "results/runs/top_regression/optuna_best")
    fixed["logging.train.output_dir"] = str(trial_dir / "training_logs") if not for_best else cfg.get("export", {}).get("training_log_dir", "training_logs")
    fixed["logging.train.experiment_name"] = (
        f"{experiment_prefix}_trial_{trial_number:03d}" if not for_best else cfg.get("export", {}).get("experiment_name", f"{experiment_prefix}_Best")
    )
    fixed["dataset.input_h5_path"] = data.get("train_h5")
    fixed["dataset.train_set"] = data.get("train_h5")
    fixed["dataset.predict_set"] = data.get("predict_h5", data.get("train_h5"))
    fixed["dataset.target.training_parameterisation"] = data.get("target_basis", fixed.get("dataset.target.training_parameterisation", "cartesian_logm"))
    fixed["dataset.target.output_dim"] = data.get("output_dim", fixed.get("dataset.target.output_dim", 8))
    fixed["dataset.cache.enabled"] = data.get("cache_enabled", fixed.get("dataset.cache.enabled", True))
    fixed["dataset.cache.naming"] = data.get("cache_naming", fixed.get("dataset.cache.naming", "simple"))
    fixed["dataset.cache.cache_dir"] = args.cache_dir if args.cache_dir is not None else data.get("cache_dir", fixed.get("dataset.cache.cache_dir", None))
    fixed["dataset.cache.rebuild"] = not bool(data.get("build_cache_if_missing", True))

    if for_best and not args.export_limited:
        limit_events = None
    else:
        limit_events = args.limit_events
    if limit_events is None and not (for_best and not args.export_limited):
        limit_events = trial_cfg.get("limit_events", None)
    fixed["dataset.limit_events"] = limit_events
    fixed["train.n_epochs"] = cfg.get("export", {}).get("n_epochs", 200) if for_best and not args.export_limited else args.max_epochs

    fixed["dataset.train_batch_size"] = resources.get("train_batch_size")
    fixed["dataset.val_batch_size"] = resources.get("val_batch_size")
    fixed["dataset.test_batch_size"] = resources.get("test_batch_size")
    fixed["dataset.train_num_workers"] = resources.get("train_num_workers")
    fixed["dataset.val_num_workers"] = resources.get("val_num_workers")
    fixed["dataset.test_num_workers"] = resources.get("test_num_workers")
    fixed["dataset.predict_num_workers"] = resources.get("predict_num_workers")
    fixed["trainer.accelerator"] = args.accelerator or resources.get("accelerator", "gpu")
    fixed["trainer.devices"] = args.devices or resources.get("devices", 1)
    fixed["trainer.precision"] = resources.get("precision", "32-true")
    fixed["general.device"] = args.device or fixed.get("general.device", "gpu")
    fixed["model.flow.sample_count"] = trial_cfg.get("flow_sample_count", fixed.get("model.flow.sample_count", 64))
    fixed["model.flow.eval_sample_count"] = min(int(trial_cfg.get("flow_sample_count", 64)), int(fixed.get("model.flow.eval_sample_count", 16)))
    fixed["predict.flow_sample_count"] = trial_cfg.get("flow_sample_count", fixed.get("predict.flow_sample_count", 64))
    fixed["predict.save_flow_samples"] = trial_cfg.get("save_flow_samples", fixed.get("predict.save_flow_samples", False))
    return {key: value for key, value in fixed.items() if value is not None or key == "dataset.limit_events"}


def write_command_script(path: Path, commands: list[list[str]]) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        "unset PYTHONPATH",
        "unset PYTHONHOME",
        "export PYTHONNOUSERSITE=1",
        "export HYDRA_FULL_ERROR=1",
        "export PYTHONUNBUFFERED=1",
        "",
    ]
    for command in commands:
        quoted = " ".join(_shell_quote(part) for part in command)
        lines.append(quoted)
    path.write_text("\n".join(lines) + "\n")
    make_executable(path)

def _shell_quote(value: Any) -> str:
    text = str(value)
    if not text:
        return "''"
    safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./:=,+-"
    if all(ch in safe for ch in text):
        return text
    return "'" + text.replace("'", "'\"'\"'") + "'"


def export_best(study, cfg: dict[str, Any], args: Any, study_dir: Path) -> None:
    if len(study.trials) == 0:
        return
    try:
        best = study.best_trial
    except ValueError:
        return
    fixed = build_fixed_overrides(cfg, args, study_dir / "best_run", int(best.number), for_best=True)
    tuned = dict(best.params)
    overrides = {**fixed, **tuned}
    write_yaml(study_dir / "best_overrides.yaml", overrides)
    command = [getattr(args, "python_executable", None) or DEFAULT_PYTHON, "-u", cfg.get("base", {}).get("entrypoint", "TopRegression.py"), "--config-name", cfg.get("base", {}).get("config_name", "top_regression")]
    command.extend(overrides_from_mapping(overrides))
    write_command_script(study_dir / "best_command.sh", [command])
    summary = {
        "number": best.number,
        "value": best.value,
        "params": best.params,
        "user_attrs": best.user_attrs,
    }
    (study_dir / "best_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def write_trials_summary(study, study_dir: Path) -> None:
    rows = []
    for trial in study.trials:
        row = {"number": trial.number, "state": str(trial.state), "value": trial.value}
        row.update({f"param_{key}": value for key, value in trial.params.items()})
        row.update({f"attr_{key}": value for key, value in trial.user_attrs.items() if isinstance(value, (str, int, float, bool))})
        rows.append(row)
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with (study_dir / "trials_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def safe_trial_attr(value, max_len: int = 180):
    """Return a short Optuna/RDB-safe trial attribute value."""
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = str(value).replace(chr(0), "")
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    text = " ".join(text.split())
    if len(text) > max_len:
        return text[:max_len] + "... <truncated; see trial files>"
    return text
