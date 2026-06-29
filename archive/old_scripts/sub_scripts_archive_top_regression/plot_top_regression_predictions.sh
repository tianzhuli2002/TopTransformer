#!/bin/bash
set -eo pipefail

export PYTHONUNBUFFERED=1

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
RUN_DIR="${RUN_DIR:?Set RUN_DIR to the prediction run directory}"
PREDICTION_CSV="${PREDICTION_CSV:-predictions.csv}"

cd "${REPO_DIR}"
python -u TopRegression.py \
  --config-name top_regression \
  hydra.job.chdir=False \
  general.mode=plot \
  outputs.run_dir="${RUN_DIR}" \
  plotting.prediction_csv="${PREDICTION_CSV}"
