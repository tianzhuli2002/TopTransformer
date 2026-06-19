from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

try:
    import optuna
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Optuna is not installed. Install with: python -m pip install optuna") from exc

from tuning.condor_backend import condor_job_running, submit_condor, write_condor_files
from tuning.metric_reader import read_trial_metrics
from tuning.objective import compute_objective
from tuning.search_space import suggest_params
from tuning.slurm_backend import slurm_job_running, submit_slurm, write_slurm_files
from tuning.study_utils import safe_trial_attr, export_best, load_yaml, str_to_bool, write_trials_summary, write_yaml
from tuning.run_trial import run_local_trial


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna wrapper for TopRegression conditional-flow tuning.")
    parser.add_argument("--study-config", required=True, type=Path)
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--storage", default=None)
    parser.add_argument("--mode", choices=["local", "condor", "slurm"], default="local")
    parser.add_argument("--n-trials", type=int, default=1)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--limit-events", type=_none_or_int, default=None)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default=None)
    parser.add_argument("--device", choices=["gpu", "cpu", "cuda"], default=None)
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--dry-run", type=str_to_bool, default=False)
    parser.add_argument("--resume", type=str_to_bool, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-best-only", action="store_true")
    parser.add_argument("--export-limited", action="store_true")
    parser.add_argument("--no-predict", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--fixed-candidates", type=Path, default=None)
    parser.add_argument("--submit-retries", type=int, default=3)
    parser.add_argument("--submit-retry-sleep", type=int, default=60)
    args = parser.parse_args()
    args.repo_dir = REPO_DIR
    return args


def _none_or_int(value: str) -> int | None:
    if str(value).lower() in {"none", "null"}:
        return None
    return int(value)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.study_config)
    args.fixed_candidate_payloads = _load_fixed_candidates(args.fixed_candidates)
    if args.fixed_candidate_payloads and args.n_trials > len(args.fixed_candidate_payloads):
        print(f"Reducing n_trials from {args.n_trials} to {len(args.fixed_candidate_payloads)} fixed candidates.")
        args.n_trials = len(args.fixed_candidate_payloads)
    study_dir = args.repo_dir / "tuning_studies" / args.study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "trials").mkdir(exist_ok=True)
    write_yaml(study_dir / "study_config_resolved.yaml", cfg)

    storage = args.storage or f"sqlite:///{study_dir / 'study.sqlite3'}"
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.NopPruner()
    direction = cfg.get("objective", {}).get("direction", "minimize")
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=bool(args.resume),
    )

    if args.export_best_only:
        export_best(study, cfg, args, study_dir)
        write_trials_summary(study, study_dir)
        return

    if args.mode == "local":
        study.optimize(lambda trial: _objective_local(trial, cfg, args, study_dir), n_trials=args.n_trials)
    elif args.mode == "condor":
        _run_condor_study(study, cfg, args, study_dir)
    else:
        _run_slurm_study(study, cfg, args, study_dir)

    export_best(study, cfg, args, study_dir)
    write_trials_summary(study, study_dir)


def _objective_local(trial, cfg: dict[str, Any], args: argparse.Namespace, study_dir: Path) -> float:
    try:
        params = _params_for_trial(trial, cfg, args)
    except ValueError as exc:
        raise optuna.TrialPruned(str(exc)) from exc
    return run_local_trial(cfg, args, trial, study_dir, params)


def _run_condor_study(study, cfg: dict[str, Any], args: argparse.Namespace, study_dir: Path) -> None:
    if args.dry_run:
        for _ in range(args.n_trials):
            trial = study.ask()
            try:
                params = _params_for_trial(trial, cfg, args)
            except ValueError:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                continue
            trial_dir = study_dir / "trials" / f"trial_{trial.number:03d}"
            write_condor_files(cfg, args, trial_dir, trial.number, params)
            value = float(trial.number)
            payload = {"objective": value, "dry_run": True, "trial_params": params}
            (trial_dir / "objective.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            study.tell(trial, value)
        return

    poll_interval = int((cfg.get("condor", {}) or {}).get("poll_interval_seconds", 60))
    max_parallel = max(int(args.max_parallel), 1)
    launched = 0
    active: list[dict[str, Any]] = []
    while launched < args.n_trials or active:
        while launched < args.n_trials and len(active) < max_parallel:
            launched += 1
            record = _submit_one_condor_trial(study, cfg, args, study_dir)
            if record is not None:
                active.append(record)

        still_active: list[dict[str, Any]] = []
        for record in active:
            if condor_job_running(record["job_id"]):
                still_active.append(record)
                continue
            _finish_condor_trial(study, cfg, record)
        active = still_active
        if active:
            time.sleep(poll_interval)


def _run_slurm_study(study, cfg: dict[str, Any], args: argparse.Namespace, study_dir: Path) -> None:
    if args.dry_run:
        for _ in range(args.n_trials):
            trial = study.ask()
            try:
                params = _params_for_trial(trial, cfg, args)
            except ValueError:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                continue
            trial_dir = study_dir / "trials" / f"trial_{trial.number:03d}"
            write_slurm_files(cfg, args, trial_dir, trial.number, params)
            value = float(trial.number)
            metrics = {"dry_run_objective": value}
            (trial_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "dry_run": True}, indent=2, sort_keys=True) + "\n")
            payload = {"objective": value, "dry_run": True, "trial_params": params, "raw_metrics": metrics}
            (trial_dir / "objective.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            trial.set_user_attr("trial_dir", safe_trial_attr(trial_dir))
            trial.set_user_attr("dry_run", True)
            study.tell(trial, value)
        return

    poll_interval = int((cfg.get("slurm", {}) or {}).get("poll_interval_seconds", 60))
    max_parallel = max(int(args.max_parallel), 1)
    launched = 0
    active: list[dict[str, Any]] = []
    while launched < args.n_trials or active:
        while launched < args.n_trials and len(active) < max_parallel:
            launched += 1
            record = _submit_one_slurm_trial(study, cfg, args, study_dir)
            if record is not None:
                active.append(record)

        still_active: list[dict[str, Any]] = []
        for record in active:
            if slurm_job_running(record["job_id"]):
                still_active.append(record)
                continue
            _finish_slurm_trial(study, cfg, record)
        active = still_active
        if active:
            time.sleep(poll_interval)


def _submit_one_condor_trial(study, cfg: dict[str, Any], args: argparse.Namespace, study_dir: Path) -> dict[str, Any] | None:
    trial = study.ask()
    try:
        params = _params_for_trial(trial, cfg, args)
    except ValueError:
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        return None
    trial_dir = study_dir / "trials" / f"trial_{trial.number:03d}"
    _, submit_file = write_condor_files(cfg, args, trial_dir, trial.number, params)
    try:
        job_id = submit_condor(submit_file, trial_dir, retries=args.submit_retries, retry_sleep_seconds=args.submit_retry_sleep)
    except Exception as exc:
        trial.set_user_attr("failure_reason", safe_trial_attr(exc))
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
        return None
    return {"trial": trial, "trial_dir": trial_dir, "params": params, "job_id": job_id}


def _submit_one_slurm_trial(study, cfg: dict[str, Any], args: argparse.Namespace, study_dir: Path) -> dict[str, Any] | None:
    trial = study.ask()
    try:
        params = _params_for_trial(trial, cfg, args)
    except ValueError:
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        return None
    trial_dir = study_dir / "trials" / f"trial_{trial.number:03d}"
    _, submit_file = write_slurm_files(cfg, args, trial_dir, trial.number, params)
    try:
        job_id = submit_slurm(submit_file, trial_dir, retries=args.submit_retries, retry_sleep_seconds=args.submit_retry_sleep)
    except Exception as exc:
        trial.set_user_attr("failure_reason", safe_trial_attr(exc))
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
        return None
    return {"trial": trial, "trial_dir": trial_dir, "params": params, "job_id": job_id}


def _load_fixed_candidates(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        candidates = payload.get("candidates", [])
    else:
        candidates = payload
    out: list[dict[str, Any]] = []
    for item in candidates:
        params = item.get("trial_params", item.get("params", item)) if isinstance(item, dict) else {}
        if not isinstance(params, dict):
            raise ValueError(f"Fixed candidate in {path} has no parameter mapping: {item!r}")
        out.append(dict(params))
    return out


def _params_for_trial(trial, cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.fixed_candidate_payloads:
        if trial.number >= len(args.fixed_candidate_payloads):
            raise ValueError(f"No fixed candidate available for trial {trial.number}")
        params = args.fixed_candidate_payloads[trial.number]
        for key, value in params.items():
            trial.suggest_categorical(key, [value])
        trial.set_user_attr("fixed_candidate_index", trial.number)
        return params
    return suggest_params(trial, cfg.get("search_space", {}) or {})


def _finish_condor_trial(study, cfg: dict[str, Any], record: dict[str, Any]) -> None:
    trial = record["trial"]
    trial_dir = record["trial_dir"]
    params = record["params"]
    try:
        exit_path = trial_dir / "trial_exit_code.txt"
        exit_code = int(exit_path.read_text().strip()) if exit_path.exists() else 1
        if exit_code != 0:
            raise RuntimeError(f"Condor trial exited with {exit_code}")
        metrics, diagnostics = read_trial_metrics(trial_dir)
        (trial_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "diagnostics": diagnostics}, indent=2, sort_keys=True) + "\n")
        objective_payload = compute_objective(metrics, cfg.get("objective", {}), params=params, output_path=trial_dir / "objective.json")
        study.tell(trial, float(objective_payload["objective"]))
    except Exception as exc:
        trial.set_user_attr("failure_reason", safe_trial_attr(exc))
        study.tell(trial, state=optuna.trial.TrialState.FAIL)


def _finish_slurm_trial(study, cfg: dict[str, Any], record: dict[str, Any]) -> None:
    trial = record["trial"]
    trial_dir = record["trial_dir"]
    params = record["params"]
    try:
        exit_path = trial_dir / "trial_exit_code.txt"
        exit_code = int(exit_path.read_text().strip()) if exit_path.exists() and exit_path.read_text().strip() else 1
        if exit_code != 0:
            raise RuntimeError(f"Slurm trial exited with {exit_code}")
        metrics, diagnostics = read_trial_metrics(trial_dir)
        (trial_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "diagnostics": diagnostics}, indent=2, sort_keys=True) + "\n")
        objective_payload = compute_objective(metrics, cfg.get("objective", {}), params=params, output_path=trial_dir / "objective.json")
        study.tell(trial, float(objective_payload["objective"]))
    except Exception as exc:
        trial.set_user_attr("failure_reason", safe_trial_attr(exc))
        study.tell(trial, state=optuna.trial.TrialState.FAIL)


if __name__ == "__main__":
    main()
