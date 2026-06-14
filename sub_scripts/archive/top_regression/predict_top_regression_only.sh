#!/bin/bash
set -eo pipefail

# ============================================================
# User configuration
# ============================================================

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"

CONFIG_NAME="${CONFIG_NAME:-top_regression}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-Transformer_TopRegression}"

DATA_DIR="${DATA_DIR:-/data/leet/FFTutorial/atlastohyper/H5Converters}"
TRAIN_H5="${TRAIN_H5:-ttbar_dilepton_top_regression_even.h5}"
TRAIN_TAG="${TRAIN_H5%.h5}"

USE_CACHE="${USE_CACHE:-true}"
CACHE_REBUILD="${CACHE_REBUILD:-false}"
PERSISTENT_CACHE_DIR="${PERSISTENT_CACHE_DIR:-/data/leet/TopTransformer/cache/${CONFIG_NAME}/${TRAIN_TAG}}"

TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-2048}"
NUM_WORKERS="${NUM_WORKERS:-7}"
LIMIT_EVENTS="${LIMIT_EVENTS:-}"

DEVICE="${DEVICE:-gpu}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-16-mixed}"

# Leave empty to auto-discover the latest checkpoint under training_logs.
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"

# Set to false if you only want the CSV and not the plots.
RUN_PLOTTING="${RUN_PLOTTING:-true}"

# ============================================================
# Job paths
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${CONDOR_JOB_ID:-manual_${RUN_STAMP}}"
JOB_ID="${RUN_TAG}"

SCRATCH_DIR="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}/top_regression_predict_${JOB_ID}}"
LOCAL_DATA_DIR="${SCRATCH_DIR}/data"
LOCAL_CACHE_DIR="${SCRATCH_DIR}/cache"

FINAL_OUTPUT_DIR="${REPO_DIR}/condor_outputs/TopRegressionPredict/${JOB_ID}"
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

echo "===== Top regression prediction job ====="
echo "Host:              $(hostname)"
echo "Start:             $(date)"
echo "Job ID:            ${JOB_ID}"
echo "Repo:              ${REPO_DIR}"
echo "Config:            ${CONFIG_NAME}"
echo "Experiment:        ${EXPERIMENT_NAME}"
echo "Input H5:          ${TRAIN_H5_SOURCE}"
echo "Scratch:           ${SCRATCH_DIR}"
echo "Output dir:        ${FINAL_OUTPUT_DIR}"
echo "Run dir:           ${RUN_DIR}"
echo "Use cache:         ${USE_CACHE}"
echo "Rebuild cache:     ${CACHE_REBUILD}"
echo "Local cache dir:   ${LOCAL_CACHE_DIR}"
echo "Persist cache dir: ${PERSISTENT_CACHE_DIR}"
echo "Device:            ${DEVICE}"
echo "Accelerator:       ${ACCELERATOR}"
echo "Precision:         ${PRECISION}"
echo "Checkpoint path:   ${CHECKPOINT_PATH:-auto-discover latest}"
echo "Run plotting:      ${RUN_PLOTTING}"
echo "Limit events:      ${LIMIT_EVENTS:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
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
# Prepare cache
# ============================================================

echo
echo "===== Preparing cache ====="

if [[ "${USE_CACHE}" == "true" ]]; then
    mkdir -p "${LOCAL_CACHE_DIR}" "${PERSISTENT_CACHE_DIR}"

    if [[ "${CACHE_REBUILD}" == "true" ]]; then
        echo "CACHE_REBUILD=true: starting from an empty scratch cache."
        rm -rf "${LOCAL_CACHE_DIR}"
        mkdir -p "${LOCAL_CACHE_DIR}"
    else
        echo "CACHE_REBUILD=false: syncing persistent cache to scratch if available."
        if find "${PERSISTENT_CACHE_DIR}" -mindepth 1 -print -quit | grep -q .; then
            rsync -a "${PERSISTENT_CACHE_DIR}/" "${LOCAL_CACHE_DIR}/"
            echo "Persistent cache synced to scratch."
            du -sh "${LOCAL_CACHE_DIR}" || true
        else
            echo "No existing persistent cache found; cache will be built in scratch."
        fi
    fi

    echo "Datamodule cache dir for this job: ${LOCAL_CACHE_DIR}"
    echo "Persistent cache dir for reuse:    ${PERSISTENT_CACHE_DIR}"
else
    echo "USE_CACHE=false: cache disabled."
fi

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
print(f"cuda_device_count={torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")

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
# Resolve checkpoint
# ============================================================

echo
echo "===== Finding checkpoint ====="

if [[ -z "${CHECKPOINT_PATH}" ]]; then
    CHECKPOINT_PATH="$ (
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
fi

if [[ -z "${CHECKPOINT_PATH}" || ! -f "${CHECKPOINT_PATH}" ]]; then
    echo "ERROR: no checkpoint found." >&2
    find "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" -maxdepth 4 -type f 2>/dev/null | head -100 || true
    exit 1
fi

echo "Checkpoint: ${CHECKPOINT_PATH}"

# ============================================================
# Prediction
# ============================================================

PREDICT_CMD=(
    python TopRegression.py
    --config-name "${CONFIG_NAME}"
    hydra.job.chdir=False

    general.mode=predict
    general.device="${DEVICE}"
    logging.train.experiment_name="${EXPERIMENT_NAME}"
    outputs.run_dir="${RUN_DIR}"

    dataset.input_h5_path="${LOCAL_TRAIN_H5}"
    dataset.train_set="${LOCAL_TRAIN_H5}"
    dataset.predict_set="${LOCAL_TRAIN_H5}"

    dataset.cache.enabled="${USE_CACHE}"
    dataset.cache.mode=disk
    dataset.cache.cache_dir="${LOCAL_CACHE_DIR}"
    dataset.cache.rebuild=false

    trainer.accelerator="${ACCELERATOR}"
    trainer.devices="${DEVICES}"
    trainer.precision="${PRECISION}"

    dataset.train_batch_size="${TEST_BATCH_SIZE}"
    dataset.val_batch_size="${TEST_BATCH_SIZE}"
    dataset.test_batch_size="${TEST_BATCH_SIZE}"

    dataset.train_num_workers="${NUM_WORKERS}"
    dataset.val_num_workers="${NUM_WORKERS}"
    dataset.test_num_workers="${NUM_WORKERS}"

    predict.checkpoint_path="${CHECKPOINT_PATH}"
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

if [[ "${RUN_PLOTTING}" == "true" ]]; then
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
else
    echo
    echo "===== Plotting skipped ====="
fi

# ============================================================
# Save outputs
# ============================================================

echo
echo "===== Saving outputs ====="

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

{
    printf 'Job finished successfully\n\n'
    printf 'Date: %s\n' "$(date)"
    printf 'Host: %s\n' "$(hostname)"
    printf 'Job ID: %s\n\n' "${JOB_ID}"

    printf 'Repo: %s\n' "${REPO_DIR}"
    printf 'Config: %s\n' "${CONFIG_NAME}"
    printf 'Experiment: %s\n' "${EXPERIMENT_NAME}"
    printf 'Git commit: %s\n\n' "${GIT_COMMIT}"

    printf 'Input H5 source: %s\n' "${TRAIN_H5_SOURCE}"
    printf 'Local H5: %s\n\n' "${LOCAL_TRAIN_H5}"

    printf 'Checkpoint: %s\n' "${CHECKPOINT_PATH}"
    printf 'Prediction CSV: %s\n' "${OUTPUT_CSV}"
    printf 'Run dir: %s\n' "${RUN_DIR}"
    printf 'Plot output dir: %s\n\n' "${PLOT_OUTPUT_DIR}"

    printf 'Device: %s\n' "${DEVICE}"
    printf 'Accelerator: %s\n' "${ACCELERATOR}"
    printf 'Precision: %s\n' "${PRECISION}"
    printf 'Devices: %s\n\n' "${DEVICES}"

    printf 'Test batch size: %s\n' "${TEST_BATCH_SIZE}"
    printf 'Num workers: %s\n' "${NUM_WORKERS}"
    printf 'Limit events: %s\n\n' "${LIMIT_EVENTS:-unset}"

    printf 'Use cache: %s\n' "${USE_CACHE}"
    printf 'Cache rebuild: %s\n' "${CACHE_REBUILD}"
    printf 'Persistent cache dir: %s\n' "${PERSISTENT_CACHE_DIR}"
    printf 'Local cache dir: %s\n' "${LOCAL_CACHE_DIR}"
    printf 'Train tag: %s\n' "${TRAIN_TAG}"
    printf 'Cache source tag: %s\n' "${TRAIN_H5}"
    printf 'Scratch: %s\n' "${SCRATCH_DIR}"
    printf 'Final output dir: %s\n\n' "${FINAL_OUTPUT_DIR}"

    printf 'Prediction command:\n%s\n\n' "${PREDICT_CMD[*]}"

    if [[ "${RUN_PLOTTING}" == "true" ]]; then
        printf 'Plotting command:\n%s\n' "${PLOT_CMD[*]}"
    else
        printf 'Plotting command:\nskipped\n'
    fi
} > "${FINAL_OUTPUT_DIR}/job_manifest.txt"

cat "${FINAL_OUTPUT_DIR}/job_manifest.txt"

echo
echo "Finished: $(date)"
