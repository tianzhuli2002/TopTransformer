#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

CONFIG="${CONFIG:-tuning/study_configs/topreg_shape_scan_v4.yaml}"
STUDY_NAME="${STUDY_NAME:-topreg_shape_scan_v4/500k_10ep}"
N_TRIALS="${N_TRIALS:-30}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
LIMIT_EVENTS="${LIMIT_EVENTS:-500000}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
MODE="${MODE:-condor}"
DRY_RUN="${DRY_RUN:-false}"

cd "${REPO}"

echo "===== topreg shape tuning v4 ====="
echo "PY=${PY}"
"${PY}" -V
echo "CONFIG=${CONFIG}"
echo "STUDY_NAME=${STUDY_NAME}"
echo "MODE=${MODE}"
echo "N_TRIALS=${N_TRIALS}"
echo "MAX_PARALLEL=${MAX_PARALLEL}"
echo "LIMIT_EVENTS=${LIMIT_EVENTS}"
echo "MAX_EPOCHS=${MAX_EPOCHS}"
echo "DRY_RUN=${DRY_RUN}"

"${PY}" tuning/optuna_top_regression.py \
  --study-config "${CONFIG}" \
  --study-name "${STUDY_NAME}" \
  --mode "${MODE}" \
  --n-trials "${N_TRIALS}" \
  --max-parallel "${MAX_PARALLEL}" \
  --limit-events "${LIMIT_EVENTS}" \
  --max-epochs "${MAX_EPOCHS}" \
  --python-executable "${PY}" \
  --dry-run "${DRY_RUN}"
