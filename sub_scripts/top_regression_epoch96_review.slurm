#!/bin/bash --login
#SBATCH -J TopEpoch96Review
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH -t 1-0
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail

# IMPORTANT: run `mkdir -p logs` before `sbatch`.
# Slurm opens the output/error files before this script body runs.

REPO_ROOT="${REPO_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformer}"
PYTHON="${PYTHON:-/mnt/iusers01/fatpou01/phy01/w00238tl/miniforge3/bin/python}"
CONFIG_NAME="${CONFIG_NAME:-top_regression_system_logdelta_tailaware_full}"
RUN_NAME="${RUN_NAME:-top_regression_system_logdelta_full}"

DATA_ROOT="${DATA_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformerH5s}"
PREDICT_H5="${PREDICT_H5:-${DATA_ROOT}/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}"
CACHE_DIR="${CACHE_DIR:-${DATA_ROOT}/.transformer_cache/${RUN_NAME}}"

BASE_RUN_DIR="${BASE_RUN_DIR:-${REPO_ROOT}/runs/${RUN_NAME}}"
REVIEW_DIR="${REVIEW_DIR:-${BASE_RUN_DIR}/review_epoch096}"
TRAINING_LOG_DIR="${TRAINING_LOG_DIR:-${BASE_RUN_DIR}/training_logs}"
CKPT="${CKPT:-auto_epoch096}"

PREDICT_LIMIT_EVENTS="${PREDICT_LIMIT_EVENTS:-100000}"
FLOW_SAMPLE_COUNT="${FLOW_SAMPLE_COUNT:-128}"
MTTBAR_SUMMARY="${MTTBAR_SUMMARY:-sample_mean}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-32-true}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1

resolve_checkpoint() {
  if [ "${CKPT}" != "auto_epoch096" ]; then
    printf '%s\n' "${CKPT}"
    return 0
  fi
  TRAINING_LOG_DIR_FOR_CKPT="${TRAINING_LOG_DIR}" "${PYTHON}" -c '
from pathlib import Path
import os
root = Path(os.environ["TRAINING_LOG_DIR_FOR_CKPT"])
matches = sorted(root.rglob("epoch=096*.ckpt"))
matches += sorted(root.rglob("096-*.ckpt"))
if not matches:
    raise SystemExit(f"No epoch-96 checkpoint found under {root}")
print(matches[0])
'
}

if [ "${DRY_RUN:-0}" = "1" ] && [ "${CKPT}" = "auto_epoch096" ]; then
  CKPT_RESOLVED="${TRAINING_LOG_DIR}/<epoch-096>.ckpt"
else
  CKPT_RESOLVED="$(resolve_checkpoint)"
fi

PREDICTION_CSV="${REVIEW_DIR}/predictions.csv"
SUMMARY_JSON="${REVIEW_DIR}/prediction_summary.json"
CMS_JSON="${REVIEW_DIR}/cms_style_eval.json"

mkdir -p "${REVIEW_DIR}" "${CACHE_DIR}"

echo "================================"
echo "TopTransformer epoch-96 review"
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Repo: ${REPO_ROOT}"
echo "Config: ${CONFIG_NAME}"
echo "Run name: ${RUN_NAME}"
echo "Review dir: ${REVIEW_DIR}"
echo "Training logs: ${TRAINING_LOG_DIR}"
echo "Checkpoint: ${CKPT_RESOLVED}"
echo "Predict H5: ${PREDICT_H5}"
echo "================================"

if [ ! -x "${PYTHON}" ]; then
  echo "ERROR: Python executable not found or not executable: ${PYTHON}"
  exit 2
fi
if [ ! -f "${PREDICT_H5}" ]; then
  echo "ERROR: PREDICT_H5 not found: ${PREDICT_H5}"
  exit 2
fi
if [ "${DRY_RUN:-0}" != "1" ] && [ ! -f "${CKPT_RESOLVED}" ]; then
  echo "ERROR: checkpoint path does not exist: ${CKPT_RESOLVED}"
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
  outputs.run_dir="${REVIEW_DIR}"
  logging.train.output_dir="${TRAINING_LOG_DIR}"
  logging.train.experiment_name="${RUN_NAME}"
  predict.checkpoint_path="${CKPT_RESOLVED}"
  predict.output_csv=predictions.csv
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
  outputs.run_dir="${REVIEW_DIR}"
  plotting.prediction_csv="${PREDICTION_CSV}"
  plotting.output_dir="${REVIEW_DIR}/plots"
  plotting.make_png=true
)

SUMMARY_CMD=(
  "${PYTHON}" -u tools/summarize_top_regression_prediction.py
  "${PREDICTION_CSV}"
  --output "${SUMMARY_JSON}"
)

CMS_EVAL_CMD=(
  "${PYTHON}" -u tools/cms_style_top_regression_eval.py
  "${PREDICTION_CSV}"
  --pred-col pred_mttbar
  --truth-col truth_mttbar
  --output "${CMS_JSON}"
)

printf 'Predict command:'
printf ' %q' "${PREDICT_CMD[@]}"
printf '\n'
printf 'Plot command:'
printf ' %q' "${PLOT_CMD[@]}"
printf '\n'
printf 'Summary command:'
printf ' %q' "${SUMMARY_CMD[@]}"
printf '\n'
printf 'CMS eval command:'
printf ' %q' "${CMS_EVAL_CMD[@]}"
printf '\n'

if [ "${DRY_RUN:-0}" = "1" ]; then
  exit 0
fi

srun "${PREDICT_CMD[@]}"
srun "${PLOT_CMD[@]}"
"${SUMMARY_CMD[@]}"
"${CMS_EVAL_CMD[@]}"
