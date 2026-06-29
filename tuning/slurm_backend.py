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


DEFAULT_SLURM = {
    "partition": "gpuA",
    "job_name_prefix": "OptunaTopFlow",
    "gpus": 1,
    "ntasks": 1,
    "cpus_per_task": 4,
    "memory": "24G",
    "time": "1-00:00:00",
    "python": "/home/leet/miniforge3/envs/TopTransformer/bin/python",
    "module_purge": True,
    "cuda_module": "libs/cuda/12.8.1",
    "account": None,
    "qos": None,
    "constraint": None,
    "extra_sbatch": [],
    "poll_interval_seconds": 60,
    "use_tmpdir": False,
}


def write_slurm_files(cfg: dict[str, Any], args: Any, trial_dir: Path, trial_number: int, params: dict[str, Any]) -> tuple[Path, Path]:
    slurm_cfg = _slurm_cfg(cfg)
    if bool(slurm_cfg.get("use_tmpdir", False)):
        raise NotImplementedError(
            "slurm.use_tmpdir=true is not implemented. CSF3 TMPDIR is available, but this backend will not "
            "silently copy multi-GB H5 inputs or caches per trial."
        )

    previous_python = getattr(args, "python_executable", None)
    args.python_executable = str(slurm_cfg["python"])
    try:
        prepare_trial_dir(cfg, args, trial_dir, trial_number, params)
    finally:
        if previous_python is None:
            try:
                delattr(args, "python_executable")
            except AttributeError:
                pass
        else:
            args.python_executable = previous_python

    runner = trial_dir / "run_slurm_trial.sh"
    command_script = trial_dir / "command.sh"
    job_name = _job_name(slurm_cfg.get("job_name_prefix", "OptunaTopFlow"), trial_number)
    extra_sbatch = slurm_cfg.get("extra_sbatch", []) or []
    if not isinstance(extra_sbatch, list) or not all(isinstance(item, str) for item in extra_sbatch):
        raise ValueError("slurm.extra_sbatch must be a list of strings.")

    lines = [
        "#!/bin/bash --login",
        f"#SBATCH -p {slurm_cfg['partition']}",
        f"#SBATCH -G {int(slurm_cfg['gpus'])}",
        f"#SBATCH --ntasks={int(slurm_cfg['ntasks'])}",
        f"#SBATCH --cpus-per-task={int(slurm_cfg['cpus_per_task'])}",
        f"#SBATCH --mem={slurm_cfg['memory']}",
        f"#SBATCH -t {slurm_cfg['time']}",
        f"#SBATCH -J {job_name}",
        f"#SBATCH -o {trial_dir / 'slurm.stdout.log'}",
        f"#SBATCH -e {trial_dir / 'slurm.stderr.log'}",
    ]
    optional_sbatch = {
        "-A": slurm_cfg.get("account"),
        "--qos=": slurm_cfg.get("qos"),
        "--constraint=": slurm_cfg.get("constraint"),
    }
    if optional_sbatch["-A"]:
        lines.append(f"#SBATCH -A {optional_sbatch['-A']}")
    if optional_sbatch["--qos="]:
        lines.append(f"#SBATCH --qos={optional_sbatch['--qos=']}")
    if optional_sbatch["--constraint="]:
        lines.append(f"#SBATCH --constraint={optional_sbatch['--constraint=']}")
    lines.extend(extra_sbatch)
    lines.extend(
        [
            "",
            "set -eo pipefail",
            "",
            f"cd {_quote(args.repo_dir)}",
            "",
            "unset PYTHONPATH",
            "unset PYTHONHOME",
            "export PYTHONNOUSERSITE=1",
            "",
            f'if [ "{str(bool(slurm_cfg["module_purge"])).lower()}" = "true" ]; then',
            "  module purge",
            "fi",
            "",
            f'if [ -n "{slurm_cfg["cuda_module"]}" ] && [ "{slurm_cfg["cuda_module"]}" != "null" ]; then',
            f"  module load {_quote(slurm_cfg['cuda_module'])}",
            "fi",
            "",
            "export PYTHONUNBUFFERED=1",
            "export HYDRA_FULL_ERROR=1",
            'export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"',
            "",
            'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            'export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            'export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            'export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            'export NUMEXPR_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            "",
            'echo "Job is using ${SLURM_GPUS:-unknown} GPU(s) with ID(s) ${CUDA_VISIBLE_DEVICES:-unset}"',
            'echo "CPUs per task: ${SLURM_CPUS_PER_TASK:-unset}"',
            'echo "Host: $(hostname)"',
            'echo "Date: $(date)"',
            "",
            f"{_quote(slurm_cfg['python'])} - <<'PY'",
            "import sys",
            'print("Python executable:", sys.executable)',
            "try:",
            "    import torch",
            '    print("Torch:", torch.__version__)',
            '    print("CUDA available:", torch.cuda.is_available())',
            "    if torch.cuda.is_available():",
            '        print("CUDA device count:", torch.cuda.device_count())',
            '        print("CUDA current device:", torch.cuda.current_device())',
            '        print("CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))',
            "except Exception as exc:",
            '    print("Torch/CUDA check failed:", repr(exc))',
            "    raise",
            "try:",
            "    import nflows",
            '    print("nflows:", getattr(nflows, "__file__", "imported"))',
            "except Exception as exc:",
            '    print("nflows import failed:", repr(exc))',
            "    raise",
            "PY",
            "",
            f"bash {_quote(command_script)}",
            'status="$?"',
            f'echo "${{status}}" > {_quote(trial_dir / "trial_exit_code.txt")}',
            'exit "${status}"',
        ]
    )
    runner.write_text("\n".join(lines) + "\n")
    make_executable(runner)
    (trial_dir / "slurm_job_id.txt").write_text("\n")
    (trial_dir / "slurm_submit_attempts.json").write_text("[]\n")
    (trial_dir / "trial_exit_code.txt").write_text("\n")
    (trial_dir / "slurm.stdout.log").touch()
    (trial_dir / "slurm.stderr.log").touch()
    return runner, runner


def submit_slurm(submit_file: Path, trial_dir: Path, retries: int = 3, retry_sleep_seconds: int = 60) -> str:
    if shutil.which("sbatch") is None:
        raise RuntimeError("sbatch is not available on PATH")
    attempts: list[dict[str, Any]] = []
    last_error = "sbatch failed"
    result = None
    for attempt in range(1, max(int(retries), 1) + 1):
        result = subprocess.run(["sbatch", str(submit_file)], text=True, capture_output=True, check=False)
        attempts.append(
            {
                "attempt": attempt,
                "returncode": result.returncode,
                "stdout": result.stdout[-4000:],
                "stderr": result.stderr[-4000:],
            }
        )
        (trial_dir / "slurm_submit_attempts.json").write_text(json.dumps(attempts, indent=2, sort_keys=True) + "\n")
        if result.returncode == 0:
            break
        last_error = result.stderr.strip() or result.stdout.strip() or f"sbatch exited with {result.returncode}"
        if attempt < max(int(retries), 1):
            time.sleep(max(int(retry_sleep_seconds), 0))
    else:
        raise RuntimeError(f"sbatch failed after {len(attempts)} attempts: {last_error[:500]}")
    assert result is not None
    match = re.search(r"Submitted batch job\s+(\d+)", result.stdout, re.IGNORECASE)
    job_id = match.group(1) if match else result.stdout.strip()
    (trial_dir / "slurm_job_id.txt").write_text(job_id + "\n")
    return job_id


def slurm_job_running(job_id: str) -> bool:
    if shutil.which("squeue") is None:
        return False
    result = subprocess.run(["squeue", "-j", str(job_id), "-h"], text=True, capture_output=True, check=False)
    return result.returncode == 0 and bool(result.stdout.strip())


def _slurm_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    merged = dict(DEFAULT_SLURM)
    merged.update(cfg.get("slurm", {}) or {})
    partition = str(merged.get("partition", "")).strip()
    if partition not in {"gpuA", "gpuL", "gpuA40GB"}:
        raise ValueError("slurm.partition must be one of gpuA, gpuL, gpuA40GB for CSF3 GPU jobs.")
    if partition == "gpuA40GB":
        raise ValueError("CSF3 gpuA40GB exists but is restricted; use gpuA or gpuL unless access is explicitly arranged.")
    if int(merged.get("gpus", 1)) <= 0:
        raise ValueError("slurm.gpus must be positive.")
    if int(merged.get("ntasks", 1)) != 1:
        raise ValueError("Normal single-process Python GPU trials should use slurm.ntasks=1.")
    cpus_per_task = int(merged.get("cpus_per_task", 12))
    if cpus_per_task <= 0 or cpus_per_task > 12 * int(merged.get("gpus", 1)):
        raise ValueError("CSF3 permits up to 12 CPU cores per A100/L40S GPU; lower slurm.cpus_per_task or raise slurm.gpus.")
    if merged.get("cuda_module") is None:
        merged["cuda_module"] = "null"
    return merged


def _job_name(prefix: Any, trial_number: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(prefix).strip() or "OptunaTopFlow")
    return f"{cleaned}_{trial_number:03d}"[:128]


def _quote(value: Any) -> str:
    text = str(value)
    if not text:
        return "''"
    safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./:=,+-"
    if all(ch in safe for ch in text):
        return text
    return "'" + text.replace("'", "'\"'\"'") + "'"
