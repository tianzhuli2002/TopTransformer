#!/usr/bin/env bash
set -eo pipefail

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
CONDA_ENV="${CONDA_ENV:-TopTransformer}"
PYTHON_BIN="${PYTHON_BIN:-/home/leet/miniforge3/envs/TopTransformer/bin/python}"
CONFIG_NAME="${CONFIG_NAME:-top_regression_cartesian_flow_tailaware_full}"
RUN_NAME="${RUN_NAME:-top_regression_tailaware_full}"
RUN_DIR="/home/leet/TopTransformer/runs/${RUN_NAME}"
CACHE_DIR="/data/leet/TopTransformer/data/.transformer_cache/top_regression_tailaware_full"
TRAIN_H5="/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5"
PREDICT_H5="/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5"

mkdir -p "${RUN_DIR}/run" "${RUN_DIR}/training_logs" "${CACHE_DIR}" "${REPO_DIR}/sub_scripts/logs" "${REPO_DIR}/sub_scripts/out" "${REPO_DIR}/sub_scripts/err"

echo "===== TopRegression tail-aware training ====="
echo "host=$(hostname)"
echo "date=$(date)"
echo "repo=${REPO_DIR}"
echo "config=${CONFIG_NAME}"
echo "run_name=${RUN_NAME}"
echo "run_dir=${RUN_DIR}"
echo "cache_dir=${CACHE_DIR}"
echo "train_h5=${TRAIN_H5}"
echo "predict_h5=${PREDICT_H5}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi: unavailable"
fi

cd "${REPO_DIR}"

CMD=(
  "${PYTHON_BIN}" -u TopRegression.py
  --config-name "${CONFIG_NAME}"
  general.mode=train
  general.device=gpu
  dataset.input_h5_path="${TRAIN_H5}"
  dataset.train_set="${TRAIN_H5}"
  dataset.predict_set="${PREDICT_H5}"
  dataset.limit_events=null
  dataset.cache.cache_dir="${CACHE_DIR}"
  outputs.run_dir="${RUN_DIR}/run"
  logging.train.output_dir="${RUN_DIR}/training_logs"
  logging.train.experiment_name="${RUN_NAME}"
  trainer.accelerator=gpu
  trainer.devices=1
  trainer.precision=32-true
)

printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

"${CMD[@]}"
