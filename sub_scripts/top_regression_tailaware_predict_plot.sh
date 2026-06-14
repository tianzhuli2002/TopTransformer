#!/usr/bin/env bash
set -eo pipefail

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
CONDA_ENV="${CONDA_ENV:-TopTransformer}"
PYTHON_BIN="${PYTHON_BIN:-/home/leet/miniforge3/envs/TopTransformer/bin/python}"
CONFIG_NAME="${CONFIG_NAME:-top_regression_cartesian_flow_tailaware_full}"
RUN_NAME="${RUN_NAME:-top_regression_tailaware_full}"
CKPT="${CKPT:-auto}"
RUN_DIR="/home/leet/TopTransformer/runs/${RUN_NAME}"
CACHE_DIR="/data/leet/TopTransformer/data/.transformer_cache/top_regression_tailaware_full"
PREDICT_H5="/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5"

mkdir -p "${RUN_DIR}/run" "${RUN_DIR}/training_logs" "${CACHE_DIR}" "${REPO_DIR}/sub_scripts/logs" "${REPO_DIR}/sub_scripts/out" "${REPO_DIR}/sub_scripts/err"

resolve_checkpoint() {
  if [[ "${CKPT}" != "auto" ]]; then
    printf '%s\n' "${CKPT}"
    return 0
  fi
  RUN_DIR_FOR_CKPT="${RUN_DIR}" "${PYTHON_BIN}" -c '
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

if [[ "${DRY_RUN:-0}" == "1" && "${CKPT}" == "auto" ]]; then
  CKPT_RESOLVED="${RUN_DIR}/training_logs/<auto-latest-or-best>.ckpt"
else
  CKPT_RESOLVED="$(resolve_checkpoint)"
fi

echo "===== TopRegression tail-aware predict + plot ====="
echo "host=$(hostname)"
echo "date=$(date)"
echo "repo=${REPO_DIR}"
echo "config=${CONFIG_NAME}"
echo "run_name=${RUN_NAME}"
echo "run_dir=${RUN_DIR}"
echo "cache_dir=${CACHE_DIR}"
echo "predict_h5=${PREDICT_H5}"
echo "checkpoint=${CKPT_RESOLVED}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi: unavailable"
fi

cd "${REPO_DIR}"

PREDICT_CMD=(
  "${PYTHON_BIN}" -u TopRegression.py
  --config-name "${CONFIG_NAME}"
  general.mode=predict
  general.device=gpu
  dataset.input_h5_path="${PREDICT_H5}"
  dataset.predict_set="${PREDICT_H5}"
  dataset.limit_events=100000
  dataset.cache.cache_dir="${CACHE_DIR}"
  outputs.run_dir="${RUN_DIR}/run"
  logging.train.output_dir="${RUN_DIR}/training_logs"
  logging.train.experiment_name="${RUN_NAME}"
  predict.checkpoint_path="${CKPT_RESOLVED}"
  predict.flow_sample_count=128
  predict.mttbar_summary=sample_mean
  trainer.accelerator=gpu
  trainer.devices=1
  trainer.precision=32-true
)

PLOT_CMD=(
  "${PYTHON_BIN}" -u TopRegression.py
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

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

"${PREDICT_CMD[@]}"
"${PLOT_CMD[@]}"
