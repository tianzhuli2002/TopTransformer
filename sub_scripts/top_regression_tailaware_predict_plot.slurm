#!/bin/bash --login
#SBATCH -J TopFlowPredPlot
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH -t 1-0
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail

# ============================================
# EDIT THESE LINES ONLY for your TopTransformer predict+plot job
# ============================================

REPO_ROOT="${REPO_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformer}"
PYTHON="${PYTHON:-/mnt/iusers01/fatpou01/phy01/w00238tl/miniforge3/envs/TopTransformer/bin/python}"


CONFIG_NAME="${CONFIG_NAME:-top_regression_system_logdelta_tailaware_full}"
RUN_NAME="${RUN_NAME:-top_regression_system_logdelta_full}"
CKPT="${CKPT:-auto}"

DATA_ROOT="${DATA_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformerH5s}"
PREDICT_H5="${PREDICT_H5:-${DATA_ROOT}/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}"

RUN_DIR="${RUN_DIR:-${REPO_ROOT}/runs/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${DATA_ROOT}/.transformer_cache/${RUN_NAME}}"

PREDICT_LIMIT_EVENTS="${PREDICT_LIMIT_EVENTS:-100000}"
FLOW_SAMPLE_COUNT="${FLOW_SAMPLE_COUNT:-128}"
MTTBAR_SUMMARY="${MTTBAR_SUMMARY:-sample_mean}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-32-true}"

# ============================================

echo "Job is using ${SLURM_GPUS:-unknown} GPU(s) with ID(s) ${CUDA_VISIBLE_DEVICES:-unset} and ${SLURM_CPUS_PER_TASK:-unset} CPU core(s)"
echo "Running ${SLURM_JOB_NAME:-manual} with ID: ${SLURM_JOB_ID:-manual}"

mkdir -p logs "${RUN_DIR}/run" "${RUN_DIR}/training_logs" "${CACHE_DIR}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

resolve_checkpoint() {
  if [ "${CKPT}" != "auto" ]; then
    printf '%s\n' "${CKPT}"
    return 0
  fi
  RUN_DIR_FOR_CKPT="${RUN_DIR}" "${PYTHON}" -c '
from pathlib import Path
import os
root = Path(os.environ["RUN_DIR_FOR_CKPT"]) / "training_logs"
checkpoints = sorted([p for p in root.rglob("*.ckpt") if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
if not checkpoints:
    raise SystemExit(f"No .ckpt files found under {root}")
best = [p for p in checkpoints if "best" in p.name.lower()]
print(best[0] if best else checkpoints[0])
'
}

if [ "${DRY_RUN:-0}" = "1" ] && [ "${CKPT}" = "auto" ]; then
  CKPT_RESOLVED="${RUN_DIR}/training_logs/<auto-latest-or-best>.ckpt"
else
  CKPT_RESOLVED="$(resolve_checkpoint)"
fi

echo "================================"
echo "Starting TopTransformer predict + plot"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "PWD before cd: $(pwd)"
echo "Repo: ${REPO_ROOT}"
echo "Python: ${PYTHON}"
echo "Config: ${CONFIG_NAME}"
echo "Run name: ${RUN_NAME}"
echo "Run dir: ${RUN_DIR}"
echo "Cache dir: ${CACHE_DIR}"
echo "Predict H5: ${PREDICT_H5}"
echo "Checkpoint: ${CKPT_RESOLVED}"
echo "================================"

if [ ! -x "${PYTHON}" ]; then
  echo "ERROR: Python executable not found or not executable: ${PYTHON}"
  exit 2
fi
if [ ! -f "${PREDICT_H5}" ]; then
  echo "ERROR: PREDICT_H5 not found: ${PREDICT_H5}"
  exit 2
fi

cd "${REPO_ROOT}" || exit 2

PREDICT_CMD=(
  "${PYTHON}" -u TopRegression.py
  --config-name "${CONFIG_NAME}"
  general.mode=predict
  general.device=gpu
  dataset.input_h5_path="${PREDICT_H5}"
  dataset.predict_set="${PREDICT_H5}"
  dataset.limit_events="${PREDICT_LIMIT_EVENTS}"
  dataset.cache.cache_dir="${CACHE_DIR}"
  outputs.run_dir="${RUN_DIR}/run"
  logging.train.output_dir="${RUN_DIR}/training_logs"
  logging.train.experiment_name="${RUN_NAME}"
  predict.checkpoint_path="${CKPT_RESOLVED}"
  predict.flow_sample_count="${FLOW_SAMPLE_COUNT}"
  predict.mttbar_summary="${MTTBAR_SUMMARY}"
  trainer.accelerator="${ACCELERATOR}"
  trainer.devices="${DEVICES}"
  trainer.precision="${PRECISION}"
)

PLOT_CMD=(
  "${PYTHON}" -u TopRegression.py
  --config-name "${CONFIG_NAME}"
  general.mode=plot
  outputs.run_dir="${RUN_DIR}/run"
  plotting.prediction_csv="${RUN_DIR}/run/predictions.csv"
  plotting.make_png=true
)

printf 'Predict command:'
printf ' %q' "${PREDICT_CMD[@]}"
printf '\n'
printf 'Plot command:'
printf ' %q' "${PLOT_CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
  exit 0
fi

START_TIME=$(date +%s)
srun "${PREDICT_CMD[@]}"
PREDICT_STATUS=$?

if [ ${PREDICT_STATUS} -ne 0 ]; then
  echo "Predict failed with status ${PREDICT_STATUS}; skipping plot."
  exit ${PREDICT_STATUS}
fi

srun "${PLOT_CMD[@]}"
PLOT_STATUS=$?
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================"
echo "Completed in $((ELAPSED / 60))m $((ELAPSED % 60))s"
echo "Status: $([ ${PLOT_STATUS} -eq 0 ] && echo SUCCESS || echo FAILED)"
echo "================================"

exit ${PLOT_STATUS}
