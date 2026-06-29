#!/bin/bash
set -eo pipefail

# ============================================================
# User configuration
# ============================================================

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"

CONFIG_NAME="${CONFIG_NAME:-top_regression}"
if [[ -n "${EXPERIMENT_NAME+x}" ]]; then
    EXPERIMENT_NAME_ALREADY_SET="${EXPERIMENT_NAME_ALREADY_SET:-true}"
else
    EXPERIMENT_NAME_ALREADY_SET="${EXPERIMENT_NAME_ALREADY_SET:-}"
fi

  flow:
    type: conditional_spline
    context_mode: top_queries
    num_layers: 8
    hidden_dim: 256
    num_bins: 8
    tail_bound: 5.0
    dropout: 0.05
    use_batch_norm: false
    base_distribution: standard_normal
    sample_count: 64
    eval_sample_count: 32
    predict_sample_count: 128
    central_prediction: mean

    
OUTPUT_MODE="${OUTPUT_MODE:-deterministic}"
FLOW_EXPERIMENT_NAME="${FLOW_EXPERIMENT_NAME:-Transformer_TopFlow}"
FLOW_SAMPLE_COUNT="${FLOW_SAMPLE_COUNT:-128}"
FLOW_EVAL_SAMPLE_COUNT="${FLOW_EVAL_SAMPLE_COUNT:-16}"
SAVE_FLOW_SAMPLES="${SAVE_FLOW_SAMPLES:-false}"
FLOW_TAIL_BOUND="${FLOW_TAIL_BOUND:-8.0}"
FLOW_NUM_LAYERS="${FLOW_NUM_LAYERS:-8}"
FLOW_NUM_BINS="${FLOW_NUM_BINS:-8}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-Transformer_TopRegression}"
if [[ "${OUTPUT_MODE}" == "flow" && -z "${EXPERIMENT_NAME_ALREADY_SET:-}" ]]; then
    EXPERIMENT_NAME="${FLOW_EXPERIMENT_NAME}"
fi

DATA_DIR="${DATA_DIR:-/data/leet/FFTutorial/atlastohyper/H5Converters}"
TRAIN_H5="${TRAIN_H5:-TtbarDilepton_TopRegression_9M_even.h5}"
TRAIN_TAG="${TRAIN_H5%.h5}"

N_EPOCHS="${N_EPOCHS:-200}"
LIMIT_EVENTS="${LIMIT_EVENTS:-}"

USE_CACHE="${USE_CACHE:-true}"
CACHE_REBUILD="${CACHE_REBUILD:-false}"
PERSISTENT_CACHE_DIR="${PERSISTENT_CACHE_DIR:-/data/leet/TopTransformer/cache/${CONFIG_NAME}/${TRAIN_TAG}}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1024}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-2048}"
NUM_WORKERS="${NUM_WORKERS:-7}"

DEVICE="${DEVICE:-gpu}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
if [[ "${OUTPUT_MODE:-deterministic}" == "flow" ]]; then
    PRECISION="${PRECISION:-32-true}"
else
    PRECISION="${PRECISION:-16-mixed}"
fi

# If your config schema already contains dataset.cache.relaxed_h5_identity,
# keep this as true. If Hydra errors, set ADD_RELAXED_CACHE_IDENTITY=false.
ADD_RELAXED_CACHE_IDENTITY="${ADD_RELAXED_CACHE_IDENTITY:-true}"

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

echo "===== Top regression job ====="
echo "Host:              $(hostname)"
echo "Start:             $(date)"
echo "Job ID:            ${JOB_ID}"
echo "Repo:              ${REPO_DIR}"
echo "Config:            ${CONFIG_NAME}"
echo "Experiment:        ${EXPERIMENT_NAME}"
echo "Output mode:       ${OUTPUT_MODE}"
echo "Flow samples:      ${FLOW_SAMPLE_COUNT}"
echo "Flow eval samples: ${FLOW_EVAL_SAMPLE_COUNT}"
echo "Flow tail bound:   ${FLOW_TAIL_BOUND}"
echo "Flow layers:       ${FLOW_NUM_LAYERS}"
echo "Flow bins:         ${FLOW_NUM_BINS}"
echo "Save flow samples: ${SAVE_FLOW_SAMPLES}"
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
    for env_name in TopTransformer reco_sb MightyMorphinTransformer HyPER; do
        if conda env list | awk '{print $1}' | grep -qx "${env_name}"; then
            conda activate "${env_name}"
            echo "Activated conda env: ${env_name}"
            return 0
        fi
    done

    echo "ERROR: none of these conda envs exist: TopTransformer, reco_sb, MightyMorphinTransformer, HyPER" >&2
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

try:
    import nflows
    print("nflows=OK")
except Exception as exc:
    print(f"nflows_import_failed={exc}")
PY

# ============================================================
# Shared Hydra overrides
# ============================================================

COMMON_DATA_OVERRIDES=(
    dataset.input_h5_path="${LOCAL_TRAIN_H5}"
    dataset.train_set="${LOCAL_TRAIN_H5}"
    dataset.predict_set="${LOCAL_TRAIN_H5}"

    dataset.cache.enabled="${USE_CACHE}"
    dataset.cache.mode=disk
    dataset.cache.cache_dir="${LOCAL_CACHE_DIR}"
    dataset.cache.source_tag="${TRAIN_H5}"

    dataset.train_batch_size="${TRAIN_BATCH_SIZE}"
    dataset.val_batch_size="${VAL_BATCH_SIZE}"
    dataset.test_batch_size="${TEST_BATCH_SIZE}"

    dataset.train_num_workers="${NUM_WORKERS}"
    dataset.val_num_workers="${NUM_WORKERS}"
    dataset.test_num_workers="${NUM_WORKERS}"
)

if [[ "${ADD_RELAXED_CACHE_IDENTITY}" == "true" ]]; then
    COMMON_DATA_OVERRIDES+=(
        dataset.cache.relaxed_h5_identity=true
    )
fi

COMMON_TRAINER_OVERRIDES=(
    trainer.accelerator="${ACCELERATOR}"
    trainer.devices="${DEVICES}"
    trainer.precision="${PRECISION}"
)

if [[ -n "${LIMIT_EVENTS}" && "${LIMIT_EVENTS}" != "0" ]]; then
    COMMON_DATA_OVERRIDES+=(
        dataset.limit_events="${LIMIT_EVENTS}"
    )
fi

# ============================================================
# Build training command
# ============================================================

TRAIN_CMD=(
    python TopRegression.py
    --config-name "${CONFIG_NAME}"
    hydra.job.chdir=False

    general.mode=train
    general.device="${DEVICE}"
    logging.train.experiment_name="${EXPERIMENT_NAME}"
    outputs.run_dir="${RUN_DIR}"
    model.output_mode="${OUTPUT_MODE}"
    model.flow.eval_sample_count="${FLOW_EVAL_SAMPLE_COUNT}"
    model.flow.tail_bound="${FLOW_TAIL_BOUND}"
    model.flow.num_layers="${FLOW_NUM_LAYERS}"
    model.flow.num_bins="${FLOW_NUM_BINS}"

    "${COMMON_DATA_OVERRIDES[@]}"
    dataset.cache.rebuild="${CACHE_REBUILD}"

    "${COMMON_TRAINER_OVERRIDES[@]}"
)

if [[ -n "${N_EPOCHS}" ]]; then
    TRAIN_CMD+=(
        train.n_epochs="${N_EPOCHS}"
    )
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
    logging.train.experiment_name="${EXPERIMENT_NAME}"
    outputs.run_dir="${RUN_DIR}"
    model.output_mode="${OUTPUT_MODE}"
    model.flow.tail_bound="${FLOW_TAIL_BOUND}"
    model.flow.num_layers="${FLOW_NUM_LAYERS}"
    model.flow.num_bins="${FLOW_NUM_BINS}"

    "${COMMON_DATA_OVERRIDES[@]}"
    dataset.cache.rebuild=false

    "${COMMON_TRAINER_OVERRIDES[@]}"

    predict.checkpoint_path="${CKPT_PATH}"
    predict.output_csv="predictions.csv"
    predict.flow_sample_count="${FLOW_SAMPLE_COUNT}"
    predict.save_flow_samples="${SAVE_FLOW_SAMPLES}"
)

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
# Sync cache back to persistent storage
# ============================================================

echo
echo "===== Syncing cache back to persistent storage ====="

if [[ "${USE_CACHE}" == "true" ]]; then
    if find "${LOCAL_CACHE_DIR}" -mindepth 1 -print -quit | grep -q .; then
        mkdir -p "${PERSISTENT_CACHE_DIR}"
        rsync -a --delete "${LOCAL_CACHE_DIR}/" "${PERSISTENT_CACHE_DIR}/"
        echo "Persistent cache updated: ${PERSISTENT_CACHE_DIR}"
        du -sh "${PERSISTENT_CACHE_DIR}" || true
    else
        echo "WARNING: local cache is empty; not syncing back."
    fi
else
    echo "USE_CACHE=false: skipping cache sync-back."
fi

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
Output mode: ${OUTPUT_MODE}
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

Use cache: ${USE_CACHE}
Cache rebuild: ${CACHE_REBUILD}
Persistent cache dir: ${PERSISTENT_CACHE_DIR}
Local cache dir: ${LOCAL_CACHE_DIR}
Train tag: ${TRAIN_TAG}
Cache source tag: ${TRAIN_H5}
Add relaxed cache identity: ${ADD_RELAXED_CACHE_IDENTITY}
Flow experiment name: ${FLOW_EXPERIMENT_NAME}
Flow sample count: ${FLOW_SAMPLE_COUNT}
Flow eval sample count: ${FLOW_EVAL_SAMPLE_COUNT}
Flow tail bound: ${FLOW_TAIL_BOUND}
Flow num layers: ${FLOW_NUM_LAYERS}
Flow num bins: ${FLOW_NUM_BINS}
Save flow samples: ${SAVE_FLOW_SAMPLES}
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
