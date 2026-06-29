from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from tuning.metric_reader import read_trial_metrics
from tuning.objective import compute_objective
from tuning.search_space import overrides_from_mapping
from tuning.study_utils import safe_trial_attr, build_fixed_overrides, write_command_script, write_yaml

DEFAULT_PYTHON = "/home/leet/miniforge3/envs/TopTransformer/bin/python"


def build_trial_commands(cfg: dict[str, Any], args: Any, trial_dir: Path, trial_number: int, params: dict[str, Any]) -> tuple[list[list[str]], list[str]]:
    entrypoint = cfg.get("base", {}).get("entrypoint", "TopRegression.py")
    config_name = cfg.get("base", {}).get("config_name", "top_regression")
    python_executable = getattr(args, "python_executable", None) or DEFAULT_PYTHON
    fixed = build_fixed_overrides(cfg, args, trial_dir, trial_number)
    train_overrides = {**fixed, **params, "general.mode": "train"}
    train_command = [python_executable, "-u", entrypoint, "--config-name", config_name]
    train_command.extend(overrides_from_mapping(train_overrides))
    commands = [train_command]

    if not args.no_predict and bool(cfg.get("trial", {}).get("predict_on_odd", True)):
        predict_overrides = {
            **fixed,
            **params,
            "general.mode": "predict",
            "dataset.input_h5_path": cfg.get("data", {}).get("predict_h5", cfg.get("data", {}).get("train_h5")),
            "dataset.predict_set": cfg.get("data", {}).get("predict_h5", cfg.get("data", {}).get("train_h5")),
            "predict.checkpoint_path": str(trial_dir / "training_logs" / fixed["logging.train.experiment_name"]),
        }
        predict_limit = cfg.get("trial", {}).get("predict_max_events")
        if args.limit_events is not None:
            predict_limit = min(int(args.limit_events), int(predict_limit)) if predict_limit is not None else int(args.limit_events)
        if predict_limit is not None:
            predict_overrides["dataset.limit_events"] = predict_limit
        predict_command = [python_executable, "-u", entrypoint, "--config-name", config_name]
        predict_command.extend(overrides_from_mapping(predict_overrides))
        commands.append(predict_command)

    if not args.no_plot and bool(cfg.get("trial", {}).get("run_plot", True)):
        plot_overrides = {**fixed, **params, "general.mode": "plot"}
        plot_command = [python_executable, "-u", entrypoint, "--config-name", config_name]
        plot_command.extend(overrides_from_mapping(plot_overrides))
        commands.append(plot_command)

    return commands, overrides_from_mapping({**fixed, **params})


def prepare_trial_dir(cfg: dict[str, Any], args: Any, trial_dir: Path, trial_number: int, params: dict[str, Any]) -> tuple[list[list[str]], list[str]]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    commands, hydra_overrides = build_trial_commands(cfg, args, trial_dir, trial_number, params)
    write_yaml(trial_dir / "overrides.yaml", {"params": params, "hydra_overrides": hydra_overrides})
    write_command_script(trial_dir / "command.sh", commands)
    return commands, hydra_overrides


def run_local_trial(cfg: dict[str, Any], args: Any, trial, study_dir: Path, params: dict[str, Any]) -> float:
    trial_dir = study_dir / "trials" / f"trial_{trial.number:03d}"
    commands, hydra_overrides = prepare_trial_dir(cfg, args, trial_dir, trial.number, params)
    if args.dry_run:
        metrics = {"dry_run_objective": float(trial.number)}
        objective_payload = {
            "objective": float(trial.number),
            "raw_metrics": metrics,
            "term_contributions": {},
            "missing_metrics": [],
            "trial_params": params,
            "hydra_overrides": hydra_overrides,
            "dry_run": True,
        }
        (trial_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "dry_run": True}, indent=2) + "\n")
        (trial_dir / "objective.json").write_text(json.dumps(objective_payload, indent=2, sort_keys=True) + "\n")
        trial.set_user_attr("trial_dir", safe_trial_attr(trial_dir))
        trial.set_user_attr("dry_run", True)
        return float(trial.number)

    stdout_path = trial_dir / "stdout.log"
    stderr_path = trial_dir / "stderr.log"
    exit_code = 0
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        for command in commands:
            result = subprocess.run(command, cwd=args.repo_dir, stdout=stdout, stderr=stderr, text=True, check=False)
            exit_code = result.returncode
            if exit_code != 0:
                break
    (trial_dir / "trial_exit_code.txt").write_text(f"{exit_code}\n")
    if exit_code != 0:
        trial.set_user_attr("failure_reason", safe_trial_attr(f"command exited with {exit_code}"))
        raise RuntimeError(f"Trial {trial.number} failed with exit code {exit_code}; see {stderr_path}")

    metrics, diagnostics = read_trial_metrics(trial_dir)
    (trial_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "diagnostics": diagnostics}, indent=2, sort_keys=True) + "\n")
    objective_payload = compute_objective(
        metrics,
        cfg.get("objective", {}),
        params=params,
        hydra_overrides=hydra_overrides,
        output_path=trial_dir / "objective.json",
    )
    trial.set_user_attr("trial_dir", safe_trial_attr(trial_dir))
    trial.set_user_attr("missing_metrics", safe_trial_attr(",".join(objective_payload.get("missing_metrics", []))))
    return float(objective_payload["objective"])
