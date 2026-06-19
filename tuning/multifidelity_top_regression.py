from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from tuning.promote_candidates import promote_top_candidates
from tuning.study_utils import load_yaml, str_to_bool, write_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run staged multi-fidelity TopRegression Optuna studies.")
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--mode", choices=["local", "condor", "slurm"], default="condor")
    parser.add_argument("--dry-run", type=str_to_bool, default=False)
    parser.add_argument("--submit-retries", type=int, default=3)
    parser.add_argument("--submit-retry-sleep", type=int, default=60)
    parser.add_argument("--only-stage", default=None)
    parser.add_argument("--start-stage", default=None)
    parser.add_argument("--stop-after-stage", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = load_yaml(args.plan)
    base_output_dir = Path(plan.get("run", {}).get("base_output_dir", "tuning_studies"))
    run_dir = REPO_DIR / base_output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(run_dir / "multifidelity_plan_resolved.yaml", plan)

    stages = _selected_stages(plan.get("stages") or [], args)
    if not stages:
        raise SystemExit("No stages selected.")

    for stage in stages:
        _run_stage(stage, args, run_dir)
        if stage.get("promote_top_n"):
            stage_dir = run_dir / str(stage["name"])
            promote_top_candidates(
                stage_dir,
                int(stage["promote_top_n"]),
                stage_dir / "promoted_candidates.json",
                stage_dir / "promoted_candidates.csv",
            )
        if args.stop_after_stage and stage["name"] == args.stop_after_stage:
            break


def _selected_stages(stages: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.only_stage:
        return [stage for stage in stages if stage.get("name") == args.only_stage]
    if not args.start_stage:
        return stages
    selected: list[dict[str, Any]] = []
    started = False
    for stage in stages:
        if stage.get("name") == args.start_stage:
            started = True
        if started:
            selected.append(stage)
    return selected


def _run_stage(stage: dict[str, Any], args: argparse.Namespace, run_dir: Path) -> None:
    name = str(stage["name"])
    stage_dir = run_dir / name
    stage_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(stage_dir / "stage_plan_resolved.yaml", stage)
    print(f"=== Stage {name} ===", flush=True)

    candidate_file = _candidate_file_for_stage(stage, run_dir)
    if bool(stage.get("prebuild_cache", False)):
        _prebuild_cache(stage, args, run_dir)

    command = _optuna_command(stage, args, candidate_file=candidate_file)
    (stage_dir / "controller_command.json").write_text(json.dumps(command, indent=2) + "\n")
    if args.dry_run:
        print("dry-run command:", " ".join(command), flush=True)
    _run_checked(command)


def _candidate_file_for_stage(stage: dict[str, Any], run_dir: Path) -> Path | None:
    mode = str(stage.get("search_space_mode", "sample"))
    if mode == "sample":
        return None
    if mode != "fixed_candidates":
        raise ValueError(f"Unsupported search_space_mode for stage {stage.get('name')}: {mode}")
    source_name = stage.get("source_stage")
    if not source_name:
        raise ValueError(f"Stage {stage.get('name')} uses fixed_candidates but has no source_stage")
    source_dir = run_dir / str(source_name)
    candidate_file = source_dir / "promoted_candidates.json"
    if not candidate_file.exists():
        top_n = int(stage.get("n_trials", 1))
        promote_top_candidates(source_dir, top_n, candidate_file, source_dir / "promoted_candidates.csv")
    return candidate_file


def _prebuild_cache(stage: dict[str, Any], args: argparse.Namespace, run_dir: Path) -> None:
    cache_dir = stage.get("cache_dir")
    if not cache_dir:
        raise ValueError(f"Stage {stage.get('name')} requested prebuild_cache without cache_dir")
    prebuild_name = f"{stage['name']}__cache_prebuild"
    prebuild_stage = dict(stage)
    prebuild_stage["name"] = prebuild_name
    prebuild_stage["study_name_suffix"] = prebuild_name
    prebuild_stage["n_trials"] = 1
    prebuild_stage["max_parallel"] = 1
    prebuild_stage["max_epochs"] = int(stage.get("prebuild_epochs", 1))
    command = _optuna_command(prebuild_stage, args, extra=["--no-plot"])
    prebuild_dir = run_dir / prebuild_name
    prebuild_dir.mkdir(parents=True, exist_ok=True)
    (prebuild_dir / "controller_command.json").write_text(json.dumps(command, indent=2) + "\n")
    print(f"prebuilding cache for stage {stage['name']} with one serial trial", flush=True)
    _run_checked(command)
    if not args.dry_run:
        cache_path = Path(str(cache_dir))
        locks = list(cache_path.glob("*.build.lock")) if cache_path.exists() else []
        if not cache_path.exists() or not any(cache_path.iterdir()) or locks:
            raise RuntimeError(
                f"Cache prebuild for {stage['name']} did not leave a ready cache at {cache_path}; "
                f"locks={locks}. Logs: {prebuild_dir}"
            )


def _optuna_command(
    stage: dict[str, Any],
    args: argparse.Namespace,
    *,
    candidate_file: Path | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    study_name = f"{args.run_name}/{stage['name']}"
    command = [
        sys.executable,
        "-u",
        "tuning/optuna_top_regression.py",
        "--study-config",
        str(stage["study_config"]),
        "--study-name",
        study_name,
        "--mode",
        args.mode,
        "--n-trials",
        str(int(stage.get("n_trials", 1))),
        "--max-parallel",
        str(int(stage.get("max_parallel", 1))),
        "--limit-events",
        str(stage.get("limit_events", "none")),
        "--max-epochs",
        str(int(stage.get("max_epochs", 1))),
        "--dry-run",
        str(bool(args.dry_run)).lower(),
        "--submit-retries",
        str(args.submit_retries),
        "--submit-retry-sleep",
        str(args.submit_retry_sleep),
    ]
    if stage.get("cache_dir") is not None:
        command.extend(["--cache-dir", str(stage["cache_dir"])])
    if candidate_file is not None:
        command.extend(["--fixed-candidates", str(candidate_file)])
    if extra:
        command.extend(extra)
    return command


def _run_checked(command: list[str]) -> None:
    result = subprocess.run(command, cwd=REPO_DIR, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
