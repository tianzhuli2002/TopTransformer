#!/bin/bash --login
#SBATCH -J TopFlowTrain
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH -t 4-0
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail

# ============================================
# EDIT THESE LINES ONLY for your TopTransformer training job
# ============================================

REPO_ROOT="${REPO_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformer}"

# Use the Python that actually passed the smoke test / has nflows.
PYTHON="${PYTHON:-/mnt/iusers01/fatpou01/phy01/w00238tl/miniforge3/bin/python}"

CONFIG_NAME="${CONFIG_NAME:-top_regression_system_logdelta_tailaware_full}"
RUN_NAME="${RUN_NAME:-top_regression_system_logdelta_full}"

DATA_ROOT="${DATA_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformerH5s}"
TRAIN_H5="${TRAIN_H5:-${DATA_ROOT}/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5}"
PREDICT_H5="${PREDICT_H5:-${DATA_ROOT}/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}"

RUN_DIR="${RUN_DIR:-${REPO_ROOT}/runs/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${DATA_ROOT}/.transformer_cache/${RUN_NAME}}"

ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-32-true}"
LIMIT_EVENTS="${LIMIT_EVENTS:-null}"

# ============================================

echo "Job is using ${SLURM_GPUS:-unknown} GPU(s) with ID(s) ${CUDA_VISIBLE_DEVICES:-unset} and ${SLURM_CPUS_PER_TASK:-unset} CPU core(s)"
echo "Running ${SLURM_JOB_NAME:-manual} with ID: ${SLURM_JOB_ID:-manual}"

mkdir -p logs "${RUN_DIR}/run" "${RUN_DIR}/training_logs" "${CACHE_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/toptransformer_mpl_${USER}}"
mkdir -p "${MPLCONFIGDIR}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

# Keep HDF5/cache work chunked to avoid memory spikes on shared nodes.
export TRANSFORMER_CACHE_CHUNK_SIZE="${TRANSFORMER_CACHE_CHUNK_SIZE:-4096}"
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

echo "================================"
echo "Starting TopTransformer training"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "PWD before cd: $(pwd)"
echo "Repo: ${REPO_ROOT}"
echo "Python: ${PYTHON}"
echo "Config: ${CONFIG_NAME}"
echo "Run name: ${RUN_NAME}"
echo "Run dir: ${RUN_DIR}"
echo "Cache dir: ${CACHE_DIR}"
echo "Train H5: ${TRAIN_H5}"
echo "Predict H5: ${PREDICT_H5}"
echo "================================"

if [ ! -x "${PYTHON}" ]; then
  echo "ERROR: Python executable not found or not executable: ${PYTHON}"
  exit 2
fi

if [ ! -f "${TRAIN_H5}" ]; then
  echo "ERROR: TRAIN_H5 not found: ${TRAIN_H5}"
  exit 2
fi

if [ ! -f "${PREDICT_H5}" ]; then
  echo "ERROR: PREDICT_H5 not found: ${PREDICT_H5}"
  exit 2
fi

cd "${REPO_ROOT}" || exit 2

"${PYTHON}" - <<'PY'
import sys
print("Python executable:", sys.executable)
try:
    import torch
    import nflows
    print("Torch:", torch.__version__)
    print("nflows:", getattr(nflows, "__file__", "imported"))
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device count:", torch.cuda.device_count())
        print("CUDA current device:", torch.cuda.current_device())
        print("CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
except Exception as exc:
    print("Import/check failed:", repr(exc))
    raise
PY

CMD=(
  "${PYTHON}" -u TopRegression.py
  --config-name "${CONFIG_NAME}"
  general.mode=train
  general.device=gpu
  dataset.input_h5_path="${TRAIN_H5}"
  dataset.train_set="${TRAIN_H5}"
  dataset.predict_set="${PREDICT_H5}"
  dataset.limit_events="${LIMIT_EVENTS}"
  dataset.cache.cache_dir="${CACHE_DIR}"
  dataset.cache.chunk_size="${TRANSFORMER_CACHE_CHUNK_SIZE}"
  outputs.run_dir="${RUN_DIR}/run"
  logging.train.output_dir="${RUN_DIR}/training_logs"
  logging.train.experiment_name="${RUN_NAME}"
  trainer.accelerator="${ACCELERATOR}"
  trainer.devices="${DEVICES}"
  trainer.precision="${PRECISION}"
)

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
  exit 0
fi

START_TIME=$(date +%s)

set +e
srun "${CMD[@]}"
STATUS=$?
set -e

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================"
echo "Completed in $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "Status: $([ ${STATUS} -eq 0 ] && echo SUCCESS || echo FAILED)"
echo "================================"

exit "${STATUS}"