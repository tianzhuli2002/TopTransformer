from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from tuning.run_trial import prepare_trial_dir
from tuning.study_utils import make_executable


def write_condor_files(cfg: dict[str, Any], args: Any, trial_dir: Path, trial_number: int, params: dict[str, Any]) -> tuple[Path, Path]:
    prepare_trial_dir(cfg, args, trial_dir, trial_number, params)
    runner = trial_dir / "run_condor_trial.sh"
    command_script = trial_dir / "command.sh"
    runner.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -o pipefail",
                "unset PYTHONPATH",
                "unset PYTHONHOME",
                "export PYTHONNOUSERSITE=1",
                "export PYTHONUNBUFFERED=1",
                "export HYDRA_FULL_ERROR=1",
                f"cd {args.repo_dir}",
                "unset PYTHONPATH",
                "unset PYTHONHOME",
                "export PYTHONNOUSERSITE=1",
                "hostname",
                "date",
                f"bash {command_script}",
                'status="$?"',
                f'echo "${{status}}" > {trial_dir / "trial_exit_code.txt"}',
                'exit "${status}"',
            ]
        )
        + "\n"
    )
    make_executable(runner)

    condor_cfg = cfg.get("condor", {}) or {}
    submit = trial_dir / "condor.submit"
    lines = [
        f"universe = {condor_cfg.get('universe', 'vanilla')}",
        f"executable = {runner}",
        f"output = {trial_dir / 'condor.stdout.log'}",
        f"error = {trial_dir / 'condor.stderr.log'}",
        f"log = {trial_dir / 'condor.log'}",
        f"getenv = {str(condor_cfg.get('getenv', False)).lower()}",
        f"should_transfer_files = {condor_cfg.get('should_transfer_files', 'IF_NEEDED')}",
        f"when_to_transfer_output = {condor_cfg.get('when_to_transfer_output', 'ON_EXIT')}",
        f"request_cpus = {condor_cfg.get('request_cpus', 1)}",
        f"request_memory = {condor_cfg.get('request_memory', '12GB')}",
        f"request_disk = {condor_cfg.get('request_disk', '12GB')}",
    ]
    request_gpus = int(condor_cfg.get("request_gpus", 1 if args.accelerator == "gpu" else 0))
    if request_gpus > 0:
        lines.append(f"request_gpus = {request_gpus}")
    requirements = str(condor_cfg.get("requirements", "") or "").strip()
    if requirements:
        lines.append(f"requirements = {requirements}")
    max_runtime_hours = condor_cfg.get("max_runtime_hours", None)
    if max_runtime_hours is not None:
        lines.append(f"+MaxRuntime = {int(float(max_runtime_hours) * 3600)}")
    lines.append("queue 1")
    submit.write_text("\n".join(lines) + "\n")
    return runner, submit


def submit_condor(submit_file: Path, trial_dir: Path, *, retries: int = 3, retry_sleep_seconds: int = 60) -> str:
    if shutil.which("condor_submit") is None:
        raise RuntimeError("condor_submit is not available on PATH")
    attempts: list[dict[str, Any]] = []
    last_error = "condor_submit failed"
    for attempt in range(1, max(int(retries), 1) + 1):
        result = subprocess.run(["condor_submit", str(submit_file)], text=True, capture_output=True, check=False)
        attempts.append({"attempt": attempt, "returncode": result.returncode, "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]})
        (trial_dir / "condor_submit_attempts.json").write_text(json.dumps(attempts, indent=2, sort_keys=True) + "\n")
        if result.returncode == 0:
            break
        last_error = result.stderr.strip() or result.stdout.strip() or f"condor_submit exited with {result.returncode}"
        if attempt < max(int(retries), 1):
            time.sleep(max(int(retry_sleep_seconds), 0))
    else:
        raise RuntimeError(f"condor_submit failed after {len(attempts)} attempts: {last_error[:500]}")
    match = re.search(r"cluster\s+(\d+)", result.stdout, re.IGNORECASE)
    job_id = match.group(1) if match else result.stdout.strip()
    (trial_dir / "condor_job_id.txt").write_text(job_id + "\n")
    return job_id


def condor_job_running(job_id: str) -> bool:
    if shutil.which("condor_q") is None:
        return False
    result = subprocess.run(["condor_q", job_id], text=True, capture_output=True, check=False)
    return job_id in result.stdout


def wait_for_condor_job(job_id: str, trial_dir: Path, poll_interval_seconds: int) -> int:
    while condor_job_running(job_id):
        time.sleep(poll_interval_seconds)
    exit_path = trial_dir / "trial_exit_code.txt"
    if not exit_path.exists():
        return 1
    try:
        return int(exit_path.read_text().strip())
    except ValueError:
        return 1
