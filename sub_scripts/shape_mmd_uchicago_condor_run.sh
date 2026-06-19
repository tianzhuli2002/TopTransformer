#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="${REPO_ROOT:-/home/leet/TopTransformer}"
PYTHON="${PYTHON:-python}"
RUN_NAME="${RUN_NAME:-shape_mmd_system_logdelta_uchicago_v1}"

cd "${REPO_ROOT}"

"${PYTHON}" tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/shape_mmd_system_logdelta_uchicago_multifidelity.yaml \
  --run-name "${RUN_NAME}" \
  --mode condor \
  --dry-run false
