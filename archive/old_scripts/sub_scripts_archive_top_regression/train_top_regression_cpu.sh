#!/bin/bash
set -eo pipefail

# ============================================================
# User configuration
# ============================================================
# ============================================================
# User configuration
# ============================================================

REPO_DIR="/home/leet/TopTransformer"

CONFIG_NAME="top_regression"
EXPERIMENT_NAME="Transformer_TopRegression"

DATA_DIR="/data/leet/FFTutorial/atlastohyper/H5Converters"
TRAIN_H5="/data/leet/FFTutorial/atlastohyper/H5Converters/ttbar_dilepton_top_regression_even.h5"

N_EPOCHS="200"
# LIMIT_EVENTS=""

TRAIN_BATCH_SIZE="128"
VAL_BATCH_SIZE="256"
TEST_BATCH_SIZE="256"
NUM_WORKERS="16"

# CACHE_REBUILD="false"

# CPU-only settings
DEVICE="cpu"
ACCELERATOR="cpu"
DEVICES="16"
PRECISION="32-true"

# ============================================================
# Job paths
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${CONDOR_JOB_ID:-manual_${RUN_STAMP}}"
JOB_ID="${RUN_TAG}"

SCRATCH_DIR="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}/top_regression_${JOB_ID}}"
LOCAL_DATA_DIR="${SCRATCH_DIR}/data"
LOCAL_CACHE_DIR="${SCRATCH_DIR}/cache"

FINAL_OUTPUT_DIR="${REPO_DIR}/condor_outputs/TopRegression/${JOB_ID}"
RUN_DIR="${REPO_DIR}/results/runs/${CONFIG_NAME}/${RUN_TAG}"

TRAIN_H5_SOURCE="${DATA_DIR}/${TRAIN_H5}"
LOCAL_TRAIN_H5="${LOCAL_DATA_DIR}/${TRAIN_H5}"

OUTPUT_CSV="${RUN_DIR}/predictions.csv"
PLOT_OUTPUT_DIR="${RUN_DIR}"

mkdir -p "${LOCAL_DATA_DIR}" "${LOCAL_CACHE_DIR}" "${FINAL_OUTPUT_DIR}" "${RUN_DIR}"

cleanup() {
    echo
    echo "===== Scratch usage ====="
    du -sh "${SCRATCH_DIR}" 2>/dev/null || true
}
trap cleanup EXIT

# ============================================================
# Job summary
# ============================================================

echo "===== Top regression CPU job ====="
echo "Host:        $(hostname)"
echo "Start:       $(date)"
echo "Job ID:      ${JOB_ID}"
echo "Repo:        ${REPO_DIR}"
echo "Config:      ${CONFIG_NAME}"
echo "Experiment:  ${EXPERIMENT_NAME}"
echo "Input H5:    ${TRAIN_H5_SOURCE}"
echo "Scratch:     ${SCRATCH_DIR}"
echo "Output dir:  ${FINAL_OUTPUT_DIR}"
echo "Run dir:     ${RUN_DIR}"
echo "Device:      ${DEVICE}"
echo "Precision:   ${PRECISION}"
echo

# ============================================================
# Stage input data
# ============================================================

echo "===== Staging input data ====="

if [[ ! -f "${TRAIN_H5_SOURCE}" ]]; then
    echo "ERROR: input H5 does not exist: ${TRAIN_H5_SOURCE}" >&2
    exit 1
fi

cp -v "${TRAIN_H5_SOURCE}" "${LOCAL_TRAIN_H5}"

# ============================================================
# Environment setup
# ============================================================

echo
echo "===== Setting up environment ====="

CONDA_SH="/home/leet/miniforge3/etc/profile.d/conda.sh"

if [[ ! -f "${CONDA_SH}" ]]; then
    echo "ERROR: could not find conda setup: ${CONDA_SH}" >&2
    exit 1
fi

source "${CONDA_SH}"

activate_env() {
    for env_name in reco_sb MightyMorphinTransformer HyPER; do
        if conda env list | awk '{print $1}' | grep -qx "${env_name}"; then
            conda activate "${env_name}"
            echo "Activated conda env: ${env_name}"
            return 0
        fi
    done

    echo "ERROR: none of these conda envs exist: reco_sb, MightyMorphinTransformer, HyPER" >&2
    return 1
}

activate_env

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${REPO_DIR}"

echo "Python: $(which python)"
python --version

python - <<'PY'
import sys
import torch

print(f"python_executable={sys.executable}")
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")

try:
    import h5py
    print(f"h5py={h5py.__version__}")
except Exception as exc:
    print(f"h5py_import_failed={exc}")

try:
    import lightning
    print(f"lightning={lightning.__version__}")
except Exception as exc:
    print(f"lightning_import_failed={exc}")
PY

# ============================================================
# Build training command
# ============================================================

TRAIN_CMD=(
    python TopRegression.py
    --config-name "${CONFIG_NAME}"
    hydra.job.chdir=False

    general.mode=train
    general.device="${DEVICE}"
    outputs.run_dir="${RUN_DIR}"

    dataset.input_h5_path="${LOCAL_TRAIN_H5}"
    dataset.train_set="${LOCAL_TRAIN_H5}"
    dataset.predict_set="${LOCAL_TRAIN_H5}"

    dataset.cache.enabled=true
    dataset.cache.mode=disk
    dataset.cache.cache_dir="${LOCAL_CACHE_DIR}"
    #dataset.cache.rebuild="${CACHE_REBUILD}"

    trainer.accelerator="${ACCELERATOR}"
    trainer.devices="${DEVICES}"
    trainer.precision="${PRECISION}"

    dataset.train_batch_size="${TRAIN_BATCH_SIZE}"
    dataset.val_batch_size="${VAL_BATCH_SIZE}"
    dataset.test_batch_size="${TEST_BATCH_SIZE}"

    dataset.train_num_workers="${NUM_WORKERS}"
    dataset.val_num_workers="${NUM_WORKERS}"
    dataset.test_num_workers="${NUM_WORKERS}"
)

if [[ -n "${N_EPOCHS}" ]]; then
    TRAIN_CMD+=(train.n_epochs="${N_EPOCHS}")
fi

if [[ -n "${LIMIT_EVENTS}" && "${LIMIT_EVENTS}" != "0" ]]; then
    TRAIN_CMD+=(dataset.limit_events="${LIMIT_EVENTS}")
fi

echo
echo "===== Training command ====="
printf ' %q' "${TRAIN_CMD[@]}"
echo
echo

"${TRAIN_CMD[@]}"

# ============================================================
# Find best checkpoint
# ============================================================

echo
echo "===== Finding checkpoint ====="

CKPT_PATH="$(
EXP_DIR="${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" python - <<'PY'
import json
import os
from pathlib import Path

exp_dir = Path(os.environ["EXP_DIR"])

if not exp_dir.exists():
    raise SystemExit(1)

versions = [p for p in exp_dir.glob("version_*") if p.is_dir()]

if not versions:
    raise SystemExit(2)

def version_number(path):
    try:
        return int(path.name.split("_", 1)[1])
    except Exception:
        return -1

versions.sort(key=lambda p: (version_number(p), p.stat().st_mtime))
latest = versions[-1]

summary_path = latest / "metrics_summary.json"

if summary_path.exists():
    summary = json.loads(summary_path.read_text())
    candidate = summary.get("best_checkpoint_path", "")
    if candidate and Path(candidate).is_file():
        print(candidate)
        raise SystemExit(0)

ckpts = sorted(
    (latest / "checkpoints").glob("*.ckpt"),
    key=lambda p: (p.name == "last.ckpt", p.stat().st_mtime),
)

if not ckpts:
    raise SystemExit(3)

for ckpt in reversed(ckpts):
    if ckpt.name != "last.ckpt":
        print(ckpt)
        raise SystemExit(0)

print(ckpts[-1])
PY
)"

if [[ -z "${CKPT_PATH}" || ! -f "${CKPT_PATH}" ]]; then
    echo "ERROR: no checkpoint found." >&2
    find "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" -maxdepth 4 -type f 2>/dev/null | head -100 || true
    exit 1
fi

echo "Checkpoint: ${CKPT_PATH}"

# ============================================================
# Prediction on training/MC file
# ============================================================

PREDICT_CMD=(
    python TopRegression.py
    --config-name "${CONFIG_NAME}"
    hydra.job.chdir=False

    general.mode=predict
    general.device="${DEVICE}"
    outputs.run_dir="${RUN_DIR}"

    dataset.input_h5_path="${LOCAL_TRAIN_H5}"
    dataset.train_set="${LOCAL_TRAIN_H5}"
    dataset.predict_set="${LOCAL_TRAIN_H5}"

    dataset.cache.enabled=true
    dataset.cache.mode=disk
    dataset.cache.cache_dir="${LOCAL_CACHE_DIR}"
    #dataset.cache.rebuild="${CACHE_REBUILD}"

    trainer.accelerator="${ACCELERATOR}"
    trainer.devices="${DEVICES}"
    trainer.precision="${PRECISION}"

    dataset.train_batch_size="${TRAIN_BATCH_SIZE}"
    dataset.val_batch_size="${VAL_BATCH_SIZE}"
    dataset.test_batch_size="${TEST_BATCH_SIZE}"

    dataset.train_num_workers="${NUM_WORKERS}"
    dataset.val_num_workers="${NUM_WORKERS}"
    dataset.test_num_workers="${NUM_WORKERS}"

    predict.checkpoint_path="${CKPT_PATH}"
    predict.output_csv="predictions.csv"
)

if [[ -n "${LIMIT_EVENTS}" && "${LIMIT_EVENTS}" != "0" ]]; then
    PREDICT_CMD+=(dataset.limit_events="${LIMIT_EVENTS}")
fi

echo
echo "===== Prediction command ====="
printf ' %q' "${PREDICT_CMD[@]}"
echo
echo

"${PREDICT_CMD[@]}"

# ============================================================
# Plot prediction diagnostics
# ============================================================

PLOT_CMD=(
    python TopRegression.py
    --config-name "${CONFIG_NAME}"
    hydra.job.chdir=False

    general.mode=plot
    outputs.run_dir="${RUN_DIR}"
    plotting.prediction_csv="predictions.csv"
)

echo
echo "===== Plotting command ====="
printf ' %q' "${PLOT_CMD[@]}"
echo
echo

"${PLOT_CMD[@]}"

# ============================================================
# Save outputs
# ============================================================

echo
echo "===== Saving outputs ====="

if [[ -d "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" ]]; then
    mkdir -p "${FINAL_OUTPUT_DIR}/training_logs"
    rsync -a "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" "${FINAL_OUTPUT_DIR}/training_logs/"
fi

if [[ -d "${RUN_DIR}" ]]; then
    mkdir -p "${FINAL_OUTPUT_DIR}/results/runs/${CONFIG_NAME}"
    rsync -a "${RUN_DIR}" "${FINAL_OUTPUT_DIR}/results/runs/${CONFIG_NAME}/"
fi

for d in outputs logs; do
    if [[ -e "${REPO_DIR}/${d}" ]]; then
        rsync -a "${REPO_DIR}/${d}" "${FINAL_OUTPUT_DIR}/"
    fi
done

cp -a "${REPO_DIR}/configs/${CONFIG_NAME}.yaml" "${FINAL_OUTPUT_DIR}/" || true
cp -a "${SCRIPT_DIR}/$(basename "$0")" "${FINAL_OUTPUT_DIR}/" || true

# ============================================================
# Manifest
# ============================================================

GIT_COMMIT="unknown"

if [[ -d "${REPO_DIR}/.git" ]]; then
    GIT_COMMIT="$(git -C "${REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    git -C "${REPO_DIR}" status --short > "${FINAL_OUTPUT_DIR}/git_status_short.txt" 2>/dev/null || true
    git -C "${REPO_DIR}" diff --stat > "${FINAL_OUTPUT_DIR}/git_diff_stat.txt" 2>/dev/null || true
fi

cat > "${FINAL_OUTPUT_DIR}/job_manifest.txt" <<EOF
Job finished successfully

Date: $(date)
Host: $(hostname)
Job ID: ${JOB_ID}

Repo: ${REPO_DIR}
Config: ${CONFIG_NAME}
Experiment: ${EXPERIMENT_NAME}
Git commit: ${GIT_COMMIT}

Input H5 source: ${TRAIN_H5_SOURCE}
Local H5: ${LOCAL_TRAIN_H5}

Checkpoint: ${CKPT_PATH}
Prediction CSV: ${OUTPUT_CSV}
Run dir: ${RUN_DIR}
Plot output dir: ${PLOT_OUTPUT_DIR}

Device: ${DEVICE}
Accelerator: ${ACCELERATOR}
Precision: ${PRECISION}
Devices: ${DEVICES}

Train batch size: ${TRAIN_BATCH_SIZE}
Val batch size: ${VAL_BATCH_SIZE}
Test batch size: ${TEST_BATCH_SIZE}
Num workers: ${NUM_WORKERS}
Limit events: ${LIMIT_EVENTS:-unset}

Cache rebuild: ${CACHE_REBUILD}
Scratch: ${SCRATCH_DIR}
Final output dir: ${FINAL_OUTPUT_DIR}

Training command:
${TRAIN_CMD[*]}

Prediction command:
${PREDICT_CMD[*]}

Plotting command:
${PLOT_CMD[*]}
EOF

cat "${FINAL_OUTPUT_DIR}/job_manifest.txt"

echo
echo "Finished: $(date)"
