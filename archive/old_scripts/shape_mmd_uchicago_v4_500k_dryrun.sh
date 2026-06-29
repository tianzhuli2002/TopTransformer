#!/usr/bin/env bash
set -eo pipefail
unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1

REPO_ROOT="${REPO_ROOT:-/home/leet/TopTransformer}"
PYTHON="${PYTHON:-/home/leet/miniforge3/envs/TopTransformer/bin/python}"
STUDY_CONFIG="${STUDY_CONFIG:-tuning/study_configs/shape_mmd_system_logdelta_uchicago_500k_v4_safe.yaml}"
STUDY_NAME="${STUDY_NAME:-shape_mmd_system_logdelta_uchicago_v4/shape_500k_10ep_safe}"
N_TRIALS="${N_TRIALS:-2}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
LIMIT_EVENTS="${LIMIT_EVENTS:-1024}"
MAX_EPOCHS="${MAX_EPOCHS:-1}"

cd "${REPO_ROOT}"
echo "Using PYTHON=${PYTHON}"
"${PYTHON}" -V
echo "Using STUDY_CONFIG=${STUDY_CONFIG}"
echo "Using STUDY_NAME=${STUDY_NAME}"
echo "N_TRIALS=${N_TRIALS} MAX_PARALLEL=${MAX_PARALLEL} LIMIT_EVENTS=${LIMIT_EVENTS} MAX_EPOCHS=${MAX_EPOCHS}"

"${PYTHON}" tuning/optuna_top_regression.py   --study-config "${STUDY_CONFIG}"   --study-name "${STUDY_NAME}"   --mode condor   --n-trials "${N_TRIALS}"   --max-parallel "${MAX_PARALLEL}"   --limit-events "${LIMIT_EVENTS}"   --max-epochs "${MAX_EPOCHS}"   --python-executable "${PYTHON}"   --dry-run true
