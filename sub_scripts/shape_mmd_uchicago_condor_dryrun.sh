#!/usr/bin/env bash
set -eo pipefail

REPO_ROOT="${REPO_ROOT:-/home/leet/TopTransformer}"
PYTHON="${PYTHON:-python}"

cd "${REPO_ROOT}"

"${PYTHON}" tuning/optuna_top_regression.py \
  --study-config tuning/study_configs/shape_mmd_system_logdelta_uchicago_500k.yaml \
  --study-name shape_mmd_uchicago_condor_dryrun \
  --mode condor \
  --n-trials 2 \
  --max-parallel 1 \
  --limit-events 1024 \
  --max-epochs 1 \
  --dry-run true

"${PYTHON}" tuning/multifidelity_top_regression.py \
  --plan tuning/study_configs/shape_mmd_system_logdelta_uchicago_multifidelity.yaml \
  --run-name shape_mmd_uchicago_plan_dryrun \
  --mode condor \
  --dry-run true
