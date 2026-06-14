#!/usr/bin/env bash
set -eo pipefail

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
RUN_NAME="${RUN_NAME:-top_regression_tailaware_full}"
export RUN_NAME

echo "===== TopRegression tail-aware train + predict + plot ====="
echo "run_name=${RUN_NAME}"
echo "date=$(date)"

bash "${REPO_DIR}/sub_scripts/top_regression_tailaware_train.sh"
bash "${REPO_DIR}/sub_scripts/top_regression_tailaware_predict_plot.sh"
