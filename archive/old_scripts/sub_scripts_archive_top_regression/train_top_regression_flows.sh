#!/bin/bash
set -eo pipefail

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

# ============================================================
# TopTransformer cartesian-logm flow training
#
# Simple cache naming:
#   <cache_root>/<h5_basename>_<target_basis>.pt
#
# This script can:
#   - use an existing persistent simple cache
#   - build/adopt the cache if it is missing
#   - sync cache to scratch for fast training
#   - sync cache back to persistent after the job
# ============================================================


# ============================================================
# 1. USER SETTINGS
# ============================================================

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
ENTRYPOINT="${ENTRYPOINT:-TopRegression.py}"

# Main config. You can set this to one of:
#   top_regression
#   top_regression_cartesian_flow_base
#   top_regression_cartesian_flow_wide
#   top_regression_cartesian_flow_wide_transformer
#   top_regression_cartesian_flow_aux_mttbar
#   top_regression_cartesian_flow_weighted_tail
#   top_regression_cartesian_flow_full
#   top_regression_cartesian_flow_full_strongtail
CONFIG_NAME="${CONFIG_NAME:-top_regression_cartesian_flow_full_strongtail}"

CONDA_ENV="${CONDA_ENV:-TopTransformer}"
CONDA_SH="${CONDA_SH:-/home/leet/miniforge3/etc/profile.d/conda.sh}"

DATA_DIR="${DATA_DIR:-/data/leet/TopTransformer/data}"

TRAIN_H5="${TRAIN_H5:-TtbarDilepton_TopRegression_partonic_truth_9M_even.h5}"
PREDICT_H5="${PREDICT_H5:-TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}"

TARGET_BASIS="${TARGET_BASIS:-cartesian_logm}"
OUTPUT_MODE="${OUTPUT_MODE:-flow}"
MODEL_OUTPUT_DIM="${MODEL_OUTPUT_DIM:-8}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-Transformer_TopFlow_FullStrongTail_CartesianLogM}"

N_EPOCHS="${N_EPOCHS:-200}"
LIMIT_EVENTS="${LIMIT_EVENTS:-}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2048}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-4096}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-2048}"

TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-8}"
VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-4}"
TEST_NUM_WORKERS="${TEST_NUM_WORKERS:-2}"
PREDICT_NUM_WORKERS="${PREDICT_NUM_WORKERS:-4}"

DEVICE="${DEVICE:-gpu}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-32-true}"

PREDICT_ON_ODD="${PREDICT_ON_ODD:-true}"
FLOW_SAMPLE_COUNT="${FLOW_SAMPLE_COUNT:-128}"
SAVE_FLOW_SAMPLES="${SAVE_FLOW_SAMPLES:-false}"

# Cache behaviour.
# If true and persistent simple cache is missing, build/adopt it before training.
BUILD_CACHE_IF_MISSING="${BUILD_CACHE_IF_MISSING:-true}"

# If true, force rebuild the persistent cache before training.
# Usually keep false.
FORCE_CACHE_REBUILD="${FORCE_CACHE_REBUILD:-false}"

# If true, train from scratch-local cache root.
# If false, train directly from persistent cache root.
USE_SCRATCH_CACHE="${USE_SCRATCH_CACHE:-true}"

CACHE_CHUNK_SIZE="${CACHE_CHUNK_SIZE:-8192}"

# Optional architecture overrides. Leave empty to use YAML/config variant.
FLOW_LINEAR_MIXING="${FLOW_LINEAR_MIXING:-}"
FLOW_EVAL_SAMPLE_COUNT="${FLOW_EVAL_SAMPLE_COUNT:-}"
FLOW_TAIL_BOUND="${FLOW_TAIL_BOUND:-}"
FLOW_NUM_BINS="${FLOW_NUM_BINS:-}"
FLOW_HIDDEN_DIM="${FLOW_HIDDEN_DIM:-}"
FLOW_NUM_LAYERS="${FLOW_NUM_LAYERS:-}"
FLOW_CONTEXT_PROJECTION="${FLOW_CONTEXT_PROJECTION:-}"
FLOW_CONTEXT_DIM="${FLOW_CONTEXT_DIM:-}"
CENTRAL_PREDICTION="${CENTRAL_PREDICTION:-}"

# Optional diagnostic/modelling overrides. Leave empty to use YAML/config variant.
AUX_MTTBAR_ENABLED="${AUX_MTTBAR_ENABLED:-}"
AUX_MTTBAR_LOSS_WEIGHT="${AUX_MTTBAR_LOSS_WEIGHT:-}"
NLL_WEIGHTING_ENABLED="${NLL_WEIGHTING_ENABLED:-}"
NLL_WEIGHTING_ALPHA="${NLL_WEIGHTING_ALPHA:-}"
NLL_WEIGHTING_MAX_WEIGHT="${NLL_WEIGHTING_MAX_WEIGHT:-}"
PREDICT_MTTBAR_SUMMARY="${PREDICT_MTTBAR_SUMMARY:-}"


# ============================================================
# 2. PATHS
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_TAG="${CONDOR_JOB_ID:-manual_${RUN_STAMP}}"
JOB_ID="${RUN_TAG}"

SCRATCH_DIR="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}/top_flow_${JOB_ID}}"

TRAIN_H5_SOURCE="${DATA_DIR}/${TRAIN_H5}"
PREDICT_H5_SOURCE="${DATA_DIR}/${PREDICT_H5}"

PERSISTENT_CACHE_ROOT="${DATA_DIR}/.transformer_cache/top_regression"
LOCAL_CACHE_ROOT="${SCRATCH_DIR}/cache/top_regression"

TRAIN_CACHE_STEM="${TRAIN_H5%.h5}_${TARGET_BASIS}"
TRAIN_CACHE_PT="${PERSISTENT_CACHE_ROOT}/${TRAIN_CACHE_STEM}.pt"
TRAIN_CACHE_MANIFEST="${TRAIN_CACHE_PT}.manifest.json"

LOCAL_TRAIN_CACHE_PT="${LOCAL_CACHE_ROOT}/${TRAIN_CACHE_STEM}.pt"
LOCAL_TRAIN_CACHE_MANIFEST="${LOCAL_TRAIN_CACHE_PT}.manifest.json"

if [[ "${USE_SCRATCH_CACHE}" == "true" ]]; then
    TRAIN_CACHE_ROOT_FOR_RUN="${LOCAL_CACHE_ROOT}"
else
    TRAIN_CACHE_ROOT_FOR_RUN="${PERSISTENT_CACHE_ROOT}"
fi

RUN_DIR="${REPO_DIR}/results/runs/${CONFIG_NAME}/${RUN_TAG}"
FINAL_OUTPUT_DIR="${REPO_DIR}/condor_outputs/TopFlow/${JOB_ID}"

ODD_PREDICTIONS_CSV="predictions_odd_100k.csv"

mkdir -p "${PERSISTENT_CACHE_ROOT}" "${LOCAL_CACHE_ROOT}" "${RUN_DIR}" "${FINAL_OUTPUT_DIR}"


# ============================================================
# 3. HELPERS
# ============================================================

cleanup() {
    echo
    echo "===== Scratch usage ====="
    du -sh "${SCRATCH_DIR}" 2>/dev/null || true
}
trap cleanup EXIT

print_resources() {
    echo
    echo "===== Resource snapshot: $* ====="
    date || true
    hostname || true
    free -h || true
    df -h "${SCRATCH_DIR}" || true
    df -h "${DATA_DIR}" || true
    nvidia-smi || true
}

run_cmd() {
    echo
    echo "===== Running command ====="
    printf ' %q' "$@"
    echo
    echo
    "$@"
}


# ============================================================
# 4. SUMMARY
# ============================================================

echo "===== TopTransformer flow training ====="
echo "Host:                 $(hostname)"
echo "Start:                $(date)"
echo "Job ID:               ${JOB_ID}"
echo
echo "Repo:                 ${REPO_DIR}"
echo "Entrypoint:           ${ENTRYPOINT}"
echo "Config:               ${CONFIG_NAME}"
echo "Experiment:           ${EXPERIMENT_NAME}"
echo
echo "Training H5:          ${TRAIN_H5_SOURCE}"
echo "Target basis:         ${TARGET_BASIS}"
echo "Output mode:          ${OUTPUT_MODE}"
echo "Model output dim:     ${MODEL_OUTPUT_DIM}"
echo
echo "Persistent cache root:${PERSISTENT_CACHE_ROOT}"
echo "Persistent cache:     ${TRAIN_CACHE_PT}"
echo "Local cache root:     ${LOCAL_CACHE_ROOT}"
echo "Local cache:          ${LOCAL_TRAIN_CACHE_PT}"
echo "Use scratch cache:    ${USE_SCRATCH_CACHE}"
echo "Build if missing:     ${BUILD_CACHE_IF_MISSING}"
echo "Force rebuild cache:  ${FORCE_CACHE_REBUILD}"
echo
echo "Predict on odd 100k:  ${PREDICT_ON_ODD}"
echo "Odd H5:               ${PREDICT_H5_SOURCE}"
echo
echo "Run dir:              ${RUN_DIR}"
echo "Final output dir:     ${FINAL_OUTPUT_DIR}"
echo
echo "Epochs:               ${N_EPOCHS}"
echo "Limit events:         ${LIMIT_EVENTS:-none}"
echo "Batch sizes:          train=${TRAIN_BATCH_SIZE}, val=${VAL_BATCH_SIZE}, test=${TEST_BATCH_SIZE}"
echo "Workers:              train=${TRAIN_NUM_WORKERS}, val=${VAL_NUM_WORKERS}, test=${TEST_NUM_WORKERS}, predict=${PREDICT_NUM_WORKERS}"
echo "Precision:            ${PRECISION}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"

print_resources "initial"


# ============================================================
# 5. CHECK INPUTS
# ============================================================

echo
echo "===== Checking inputs ====="

if [[ ! -f "${TRAIN_H5_SOURCE}" ]]; then
    echo "ERROR: missing training H5:"
    echo "  ${TRAIN_H5_SOURCE}"
    exit 10
fi

echo "Training H5 exists:"
ls -lh "${TRAIN_H5_SOURCE}"

if [[ "${PREDICT_ON_ODD}" == "true" && ! -f "${PREDICT_H5_SOURCE}" ]]; then
    echo "ERROR: missing prediction H5:"
    echo "  ${PREDICT_H5_SOURCE}"
    exit 40
fi


# ============================================================
# 6. ENVIRONMENT
# ============================================================

echo
echo "===== Setting up environment ====="

if [[ ! -f "${CONDA_SH}" ]]; then
    echo "ERROR: missing conda setup script:"
    echo "  ${CONDA_SH}"
    exit 20
fi

source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${REPO_DIR}"

echo "Python: $(which python)"
python --version

python - <<'PY'
import sys
import torch
import hydra
import lightning
import h5py
import nflows

print(f"python_executable={sys.executable}")
print(f"torch={torch.__version__}")
print(f"lightning={lightning.__version__}")
print(f"h5py={h5py.__version__}")
print("hydra=OK")
print("nflows=OK")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"cuda_device_count={torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")
PY

if [[ "${DEVICE}" == "gpu" || "${DEVICE}" == "cuda" || "${ACCELERATOR}" == "gpu" ]]; then
    python - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    print("ERROR: GPU requested but torch.cuda.is_available() is false.", file=sys.stderr)
    sys.exit(1)
PY
fi

print_resources "after environment"


# ============================================================
# 7. COMMON HYDRA OVERRIDES
# ============================================================

TARGET_OVERRIDES=(
    model.output_mode="${OUTPUT_MODE}"
    model.output_dim="${MODEL_OUTPUT_DIM}"
    dataset.target.training_parameterisation="${TARGET_BASIS}"
    dataset.target.output_dim="${MODEL_OUTPUT_DIM}"
)

FLOW_OVERRIDES=()

if [[ -n "${FLOW_LINEAR_MIXING}" ]]; then
    FLOW_OVERRIDES+=(model.flow.linear_mixing="${FLOW_LINEAR_MIXING}")
fi

if [[ -n "${FLOW_EVAL_SAMPLE_COUNT}" ]]; then
    FLOW_OVERRIDES+=(model.flow.eval_sample_count="${FLOW_EVAL_SAMPLE_COUNT}")
fi

if [[ -n "${FLOW_TAIL_BOUND}" ]]; then
    FLOW_OVERRIDES+=(model.flow.tail_bound="${FLOW_TAIL_BOUND}")
fi

if [[ -n "${FLOW_NUM_BINS}" ]]; then
    FLOW_OVERRIDES+=(model.flow.num_bins="${FLOW_NUM_BINS}")
fi

if [[ -n "${FLOW_HIDDEN_DIM}" ]]; then
    FLOW_OVERRIDES+=(model.flow.hidden_dim="${FLOW_HIDDEN_DIM}")
fi

if [[ -n "${FLOW_NUM_LAYERS}" ]]; then
    FLOW_OVERRIDES+=(model.flow.num_layers="${FLOW_NUM_LAYERS}")
fi

if [[ -n "${FLOW_CONTEXT_PROJECTION}" ]]; then
    FLOW_OVERRIDES+=(model.flow.context_projection="${FLOW_CONTEXT_PROJECTION}")
fi

if [[ -n "${FLOW_CONTEXT_DIM}" ]]; then
    FLOW_OVERRIDES+=(model.flow.context_dim="${FLOW_CONTEXT_DIM}")
fi

if [[ -n "${CENTRAL_PREDICTION}" ]]; then
    FLOW_OVERRIDES+=(model.flow.central_prediction="${CENTRAL_PREDICTION}")
fi

DIAGNOSTIC_MODEL_OVERRIDES=()

if [[ -n "${AUX_MTTBAR_ENABLED}" ]]; then
    DIAGNOSTIC_MODEL_OVERRIDES+=(model.auxiliary.mttbar.enabled="${AUX_MTTBAR_ENABLED}")
fi

if [[ -n "${AUX_MTTBAR_LOSS_WEIGHT}" ]]; then
    DIAGNOSTIC_MODEL_OVERRIDES+=(model.auxiliary.mttbar.loss_weight="${AUX_MTTBAR_LOSS_WEIGHT}")
fi

if [[ -n "${NLL_WEIGHTING_ENABLED}" ]]; then
    DIAGNOSTIC_MODEL_OVERRIDES+=(train.nll_weighting.enabled="${NLL_WEIGHTING_ENABLED}")
fi

if [[ -n "${NLL_WEIGHTING_ALPHA}" ]]; then
    DIAGNOSTIC_MODEL_OVERRIDES+=(train.nll_weighting.alpha="${NLL_WEIGHTING_ALPHA}")
fi

if [[ -n "${NLL_WEIGHTING_MAX_WEIGHT}" ]]; then
    DIAGNOSTIC_MODEL_OVERRIDES+=(train.nll_weighting.max_weight="${NLL_WEIGHTING_MAX_WEIGHT}")
fi

if [[ -n "${PREDICT_MTTBAR_SUMMARY}" ]]; then
    DIAGNOSTIC_MODEL_OVERRIDES+=(predict.mttbar_summary="${PREDICT_MTTBAR_SUMMARY}")
fi

TRAINER_OVERRIDES=(
    trainer.accelerator="${ACCELERATOR}"
    trainer.devices="${DEVICES}"
    trainer.precision="${PRECISION}"
)


# ============================================================
# 8. BUILD OR ADOPT TRAINING CACHE IF NEEDED
# ============================================================

echo
echo "===== Persistent cache status before build/adoption ====="

if [[ -f "${TRAIN_CACHE_PT}" ]]; then
    echo "Persistent simple cache already exists:"
    ls -lh "${TRAIN_CACHE_PT}" "${TRAIN_CACHE_MANIFEST}" 2>/dev/null || true
else
    echo "Persistent simple cache is missing:"
    echo "  ${TRAIN_CACHE_PT}"
fi

if [[ "${FORCE_CACHE_REBUILD}" == "true" || ! -f "${TRAIN_CACHE_PT}" ]]; then
    if [[ "${BUILD_CACHE_IF_MISSING}" != "true" && "${FORCE_CACHE_REBUILD}" != "true" ]]; then
        echo "ERROR: cache is missing and BUILD_CACHE_IF_MISSING is not true."
        echo "Missing:"
        echo "  ${TRAIN_CACHE_PT}"
        exit 11
    fi

    echo
    echo "===== Building/adopting persistent simple cache ====="

    CACHE_FORCE_FLAG="false"
    if [[ "${FORCE_CACHE_REBUILD}" == "true" ]]; then
        CACHE_FORCE_FLAG="true"
    fi

    CACHE_CMD=(
        python -u "${ENTRYPOINT}"
        --config-name "${CONFIG_NAME}"
        hydra.job.chdir=False

        general.mode=cache
        general.device=cpu

        "${TARGET_OVERRIDES[@]}"
        "${FLOW_OVERRIDES[@]}"
        "${DIAGNOSTIC_MODEL_OVERRIDES[@]}"

        dataset.input_h5_path="${TRAIN_H5_SOURCE}"
        dataset.train_set="${TRAIN_H5_SOURCE}"
        dataset.predict_set="${TRAIN_H5_SOURCE}"

        dataset.cache.enabled=true
        dataset.cache.mode=disk
        dataset.cache.naming=simple
        dataset.cache.cache_dir="${PERSISTENT_CACHE_ROOT}"
        dataset.cache.force_reload="${CACHE_FORCE_FLAG}"
        dataset.cache.rebuild="${CACHE_FORCE_FLAG}"
        dataset.cache.chunk_size="${CACHE_CHUNK_SIZE}"

        dataset.train_num_workers=0
        dataset.val_num_workers=0
        dataset.test_num_workers=0
        dataset.predict_num_workers=0
        dataset.pin_memory=false
        dataset.persistent_workers=false
        dataset.prefetch_factor=null

        trainer.accelerator=cpu
        trainer.devices=1
        trainer.precision=32-true
    )

    if [[ -n "${LIMIT_EVENTS}" && "${LIMIT_EVENTS}" != "0" ]]; then
        CACHE_CMD+=(dataset.limit_events="${LIMIT_EVENTS}")
    fi

    echo
    echo "===== Cache command ====="
    printf ' %q' "${CACHE_CMD[@]}"
    echo
    echo

    "${CACHE_CMD[@]}"
fi

echo
echo "===== Persistent cache status after build/adoption ====="

if [[ ! -f "${TRAIN_CACHE_PT}" ]]; then
    echo "ERROR: simple training cache still missing after build/adoption:"
    echo "  ${TRAIN_CACHE_PT}"
    echo
    echo "Nearby cache files:"
    find "${PERSISTENT_CACHE_ROOT}" -maxdepth 3 -name "*${TRAIN_CACHE_STEM}*.pt" -lh 2>/dev/null || true
    exit 12
fi

ls -lh "${TRAIN_CACHE_PT}" "${TRAIN_CACHE_MANIFEST}" 2>/dev/null || true
du -sh "${PERSISTENT_CACHE_ROOT}" || true


# ============================================================
# 9. SYNC TRAINING CACHE TO SCRATCH
# ============================================================

if [[ "${USE_SCRATCH_CACHE}" == "true" ]]; then
    echo
    echo "===== Syncing simple cache to scratch ====="

    mkdir -p "${LOCAL_CACHE_ROOT}"

    rsync -ah --info=progress2 \
        "${TRAIN_CACHE_PT}" \
        "${LOCAL_CACHE_ROOT}/"

    if [[ -f "${TRAIN_CACHE_MANIFEST}" ]]; then
        rsync -ah --info=progress2 \
            "${TRAIN_CACHE_MANIFEST}" \
            "${LOCAL_CACHE_ROOT}/"
    fi

    echo "Scratch cache after sync:"
    ls -lh "${LOCAL_CACHE_ROOT}" || true
    du -sh "${LOCAL_CACHE_ROOT}" || true

    print_resources "after cache sync"
else
    echo
    echo "===== Training directly from persistent cache root ====="
    echo "Cache root for run: ${TRAIN_CACHE_ROOT_FOR_RUN}"
fi


# ============================================================
# 10. TRAIN
# ============================================================

TRAIN_DATA_OVERRIDES=(
    dataset.input_h5_path="${TRAIN_H5_SOURCE}"
    dataset.train_set="${TRAIN_H5_SOURCE}"
    dataset.predict_set="${TRAIN_H5_SOURCE}"

    dataset.cache.enabled=true
    dataset.cache.mode=disk
    dataset.cache.naming=simple
    dataset.cache.cache_dir="${TRAIN_CACHE_ROOT_FOR_RUN}"
    dataset.cache.force_reload=false
    dataset.cache.rebuild=false
    dataset.cache.chunk_size="${CACHE_CHUNK_SIZE}"

    dataset.train_batch_size="${TRAIN_BATCH_SIZE}"
    dataset.val_batch_size="${VAL_BATCH_SIZE}"
    dataset.test_batch_size="${TEST_BATCH_SIZE}"

    dataset.train_num_workers="${TRAIN_NUM_WORKERS}"
    dataset.val_num_workers="${VAL_NUM_WORKERS}"
    dataset.test_num_workers="${TEST_NUM_WORKERS}"
    dataset.predict_num_workers="${PREDICT_NUM_WORKERS}"
)

if [[ -n "${LIMIT_EVENTS}" && "${LIMIT_EVENTS}" != "0" ]]; then
    TRAIN_DATA_OVERRIDES+=(dataset.limit_events="${LIMIT_EVENTS}")
fi

TRAIN_CMD=(
    python -u "${ENTRYPOINT}"
    --config-name "${CONFIG_NAME}"
    hydra.job.chdir=False

    general.mode=train
    general.device="${DEVICE}"
    logging.train.experiment_name="${EXPERIMENT_NAME}"
    outputs.run_dir="${RUN_DIR}"

    "${TARGET_OVERRIDES[@]}"
    "${FLOW_OVERRIDES[@]}"
    "${DIAGNOSTIC_MODEL_OVERRIDES[@]}"
    "${TRAIN_DATA_OVERRIDES[@]}"
    "${TRAINER_OVERRIDES[@]}"

    train.n_epochs="${N_EPOCHS}"
)

echo
echo "===== Training command ====="
printf ' %q' "${TRAIN_CMD[@]}"
echo
echo

"${TRAIN_CMD[@]}"

print_resources "after training"


# ============================================================
# 11. SYNC CACHE BACK TO PERSISTENT
# ============================================================

if [[ "${USE_SCRATCH_CACHE}" == "true" ]]; then
    echo
    echo "===== Syncing scratch cache back to persistent ====="

    mkdir -p "${PERSISTENT_CACHE_ROOT}"

    if [[ -f "${LOCAL_TRAIN_CACHE_PT}" ]]; then
        rsync -ah --info=progress2 \
            "${LOCAL_TRAIN_CACHE_PT}" \
            "${PERSISTENT_CACHE_ROOT}/"
    fi

    if [[ -f "${LOCAL_TRAIN_CACHE_MANIFEST}" ]]; then
        rsync -ah --info=progress2 \
            "${LOCAL_TRAIN_CACHE_MANIFEST}" \
            "${PERSISTENT_CACHE_ROOT}/"
    fi

    echo "Persistent cache after sync-back:"
    ls -lh "${TRAIN_CACHE_PT}" "${TRAIN_CACHE_MANIFEST}" 2>/dev/null || true
fi


# ============================================================
# 12. FIND BEST CHECKPOINT
# ============================================================

echo
echo "===== Finding best checkpoint ====="

CKPT_PATH="$(
EXP_DIR="${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" python - <<'PY'
import json
import os
from pathlib import Path

exp_dir = Path(os.environ["EXP_DIR"])
if not exp_dir.exists():
    raise SystemExit(f"No experiment directory found: {exp_dir}")

versions = [p for p in exp_dir.glob("version_*") if p.is_dir()]
if not versions:
    raise SystemExit(f"No version_* directories found under {exp_dir}")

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
    raise SystemExit(f"No checkpoints found under {latest / 'checkpoints'}")

for ckpt in reversed(ckpts):
    if ckpt.name != "last.ckpt":
        print(ckpt)
        raise SystemExit(0)

print(ckpts[-1])
PY
)"

if [[ -z "${CKPT_PATH}" || ! -f "${CKPT_PATH}" ]]; then
    echo "ERROR: no checkpoint found under ${REPO_DIR}/training_logs/${EXPERIMENT_NAME}"
    find "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" -maxdepth 4 -type f 2>/dev/null | head -100 || true
    exit 30
fi

echo "Best checkpoint: ${CKPT_PATH}"


# ============================================================
# 13. OPTIONAL ODD 100K PREDICTION
# ============================================================

if [[ "${PREDICT_ON_ODD}" == "true" ]]; then
    echo
    echo "===== Running odd 100k prediction ====="

    PREDICT_ODD_CMD=(
        python -u "${ENTRYPOINT}"
        --config-name "${CONFIG_NAME}"
        hydra.job.chdir=False

        general.mode=predict
        general.device="${DEVICE}"
        logging.train.experiment_name="${EXPERIMENT_NAME}"
        outputs.run_dir="${RUN_DIR}"

        "${TARGET_OVERRIDES[@]}"
        "${FLOW_OVERRIDES[@]}"
        "${DIAGNOSTIC_MODEL_OVERRIDES[@]}"

        dataset.input_h5_path="${PREDICT_H5_SOURCE}"
        dataset.predict_set="${PREDICT_H5_SOURCE}"

        # 100k is small enough that cache disabled is fine.
        # Set PREDICT_CACHE_ENABLED=true if you want it cached too.
        dataset.cache.enabled="${PREDICT_CACHE_ENABLED:-false}"
        dataset.cache.mode=disk
        dataset.cache.naming=simple
        dataset.cache.cache_dir="${PERSISTENT_CACHE_ROOT}"
        dataset.cache.force_reload=false
        dataset.cache.rebuild=false

        dataset.test_batch_size="${TEST_BATCH_SIZE}"
        dataset.train_num_workers=0
        dataset.val_num_workers=0
        dataset.test_num_workers="${PREDICT_NUM_WORKERS}"
        dataset.predict_num_workers="${PREDICT_NUM_WORKERS}"

        "${TRAINER_OVERRIDES[@]}"

        predict.checkpoint_path="${CKPT_PATH}"
        predict.output_csv="${ODD_PREDICTIONS_CSV}"
        predict.flow_sample_count="${FLOW_SAMPLE_COUNT}"
        predict.save_flow_samples="${SAVE_FLOW_SAMPLES}"
    )

    echo
    echo "===== Odd prediction command ====="
    printf ' %q' "${PREDICT_ODD_CMD[@]}"
    echo
    echo

    "${PREDICT_ODD_CMD[@]}"

    PLOT_ODD_CMD=(
        python -u "${ENTRYPOINT}"
        --config-name "${CONFIG_NAME}"
        hydra.job.chdir=False
        general.mode=plot
        outputs.run_dir="${RUN_DIR}"
        plotting.prediction_csv="${ODD_PREDICTIONS_CSV}"
    )

    echo
    echo "===== Odd plotting command ====="
    printf ' %q' "${PLOT_ODD_CMD[@]}"
    echo
    echo

    "${PLOT_ODD_CMD[@]}"
fi

print_resources "after prediction"


# ============================================================
# 14. SAVE OUTPUTS
# ============================================================

echo
echo "===== Saving outputs ====="

mkdir -p "${FINAL_OUTPUT_DIR}"

if [[ -d "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" ]]; then
    mkdir -p "${FINAL_OUTPUT_DIR}/training_logs"
    rsync -a "${REPO_DIR}/training_logs/${EXPERIMENT_NAME}" "${FINAL_OUTPUT_DIR}/training_logs/"
fi

if [[ -d "${RUN_DIR}" ]]; then
    mkdir -p "${FINAL_OUTPUT_DIR}/results/runs/${CONFIG_NAME}"
    rsync -a "${RUN_DIR}" "${FINAL_OUTPUT_DIR}/results/runs/${CONFIG_NAME}/"
fi

cp -a "${REPO_DIR}/configs/${CONFIG_NAME}.yaml" "${FINAL_OUTPUT_DIR}/" || true
cp -a "${SCRIPT_DIR}/$(basename "$0")" "${FINAL_OUTPUT_DIR}/" || true

if [[ -d "${REPO_DIR}/.git" ]]; then
    git -C "${REPO_DIR}" status --short > "${FINAL_OUTPUT_DIR}/git_status_short.txt" 2>/dev/null || true
    git -C "${REPO_DIR}" diff --stat > "${FINAL_OUTPUT_DIR}/git_diff_stat.txt" 2>/dev/null || true
fi


# ============================================================
# 15. MANIFEST
# ============================================================

GIT_COMMIT="unknown"
if [[ -d "${REPO_DIR}/.git" ]]; then
    GIT_COMMIT="$(git -C "${REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

cat > "${FINAL_OUTPUT_DIR}/job_manifest.txt" <<EOF
Job finished successfully

Date: $(date)
Host: $(hostname)
Job ID: ${JOB_ID}

Repository: ${REPO_DIR}
Entrypoint: ${ENTRYPOINT}
Config: ${CONFIG_NAME}
Experiment: ${EXPERIMENT_NAME}
Git commit: ${GIT_COMMIT}

Output mode: ${OUTPUT_MODE}
Target basis: ${TARGET_BASIS}
Model output dim: ${MODEL_OUTPUT_DIM}

Training H5 source: ${TRAIN_H5_SOURCE}
Persistent cache root: ${PERSISTENT_CACHE_ROOT}
Persistent train cache: ${TRAIN_CACHE_PT}
Local cache root: ${LOCAL_CACHE_ROOT}
Local train cache: ${LOCAL_TRAIN_CACHE_PT}
Use scratch cache: ${USE_SCRATCH_CACHE}
Build cache if missing: ${BUILD_CACHE_IF_MISSING}
Force cache rebuild: ${FORCE_CACHE_REBUILD}

Checkpoint: ${CKPT_PATH}
Run dir: ${RUN_DIR}
Final output dir: ${FINAL_OUTPUT_DIR}

Odd prediction enabled: ${PREDICT_ON_ODD}
Odd prediction H5: ${PREDICT_H5_SOURCE}
Odd predictions: ${RUN_DIR}/${ODD_PREDICTIONS_CSV}

Epochs: ${N_EPOCHS}
Limit events: ${LIMIT_EVENTS:-none}

Train batch size: ${TRAIN_BATCH_SIZE}
Val batch size: ${VAL_BATCH_SIZE}
Test batch size: ${TEST_BATCH_SIZE}

Train workers: ${TRAIN_NUM_WORKERS}
Val workers: ${VAL_NUM_WORKERS}
Test workers: ${TEST_NUM_WORKERS}
Predict workers: ${PREDICT_NUM_WORKERS}

Device: ${DEVICE}
Accelerator: ${ACCELERATOR}
Devices: ${DEVICES}
Precision: ${PRECISION}

Flow sample count: ${FLOW_SAMPLE_COUNT}
Save flow samples: ${SAVE_FLOW_SAMPLES}

Optional overrides:
FLOW_LINEAR_MIXING=${FLOW_LINEAR_MIXING}
FLOW_EVAL_SAMPLE_COUNT=${FLOW_EVAL_SAMPLE_COUNT}
FLOW_TAIL_BOUND=${FLOW_TAIL_BOUND}
FLOW_NUM_BINS=${FLOW_NUM_BINS}
FLOW_HIDDEN_DIM=${FLOW_HIDDEN_DIM}
FLOW_NUM_LAYERS=${FLOW_NUM_LAYERS}
FLOW_CONTEXT_PROJECTION=${FLOW_CONTEXT_PROJECTION}
FLOW_CONTEXT_DIM=${FLOW_CONTEXT_DIM}
CENTRAL_PREDICTION=${CENTRAL_PREDICTION}
AUX_MTTBAR_ENABLED=${AUX_MTTBAR_ENABLED}
AUX_MTTBAR_LOSS_WEIGHT=${AUX_MTTBAR_LOSS_WEIGHT}
NLL_WEIGHTING_ENABLED=${NLL_WEIGHTING_ENABLED}
NLL_WEIGHTING_ALPHA=${NLL_WEIGHTING_ALPHA}
NLL_WEIGHTING_MAX_WEIGHT=${NLL_WEIGHTING_MAX_WEIGHT}
PREDICT_MTTBAR_SUMMARY=${PREDICT_MTTBAR_SUMMARY}

Training command:
${TRAIN_CMD[*]}
EOF

if [[ "${PREDICT_ON_ODD}" == "true" ]]; then
    cat >> "${FINAL_OUTPUT_DIR}/job_manifest.txt" <<EOF

Odd prediction command:
${PREDICT_ODD_CMD[*]}

Odd plotting command:
${PLOT_ODD_CMD[*]}
EOF
fi

cat "${FINAL_OUTPUT_DIR}/job_manifest.txt"

print_resources "final"

echo
echo "Finished: $(date)"
