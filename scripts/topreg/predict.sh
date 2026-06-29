#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

cd "${REPO}"

find_checkpoint() {
  if [[ -n "${CHECKPOINT:-}" ]]; then
    [[ -f "${CHECKPOINT}" ]] || { echo "CHECKPOINT not found: ${CHECKPOINT}" >&2; return 1; }
    printf '%s\n' "${CHECKPOINT}"
    return 0
  fi
  local root="${RUN_ROOT}/training_logs"
  local found
  found="$(find "${root}" -type f -name '*.ckpt' ! -name 'last.ckpt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
  if [[ -z "${found}" ]]; then
    found="$(find "${root}" -type f -name '*.ckpt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
  fi
  [[ -n "${found}" ]] || { echo "No checkpoint found under ${root}; set CHECKPOINT=/path/to/file.ckpt" >&2; return 1; }
  printf '%s\n' "${found}"
}

CHECKPOINT="$(find_checkpoint)"
mkdir -p "${RUN_ROOT}/run"

cmd=(
  "${PY}" -u TopRegression.py --config-name "${CONFIG_NAME}"
  hydra.job.chdir=false
  general.mode=predict
  general.run_name="${RUN_NAME}"
  dataset.input_h5_path="${PRED_H5}"
  dataset.predict_set="${PRED_H5}"
  dataset.cache.cache_dir="${CACHE_DIR}"
  logging.train.output_dir="${RUN_ROOT}/training_logs"
  logging.train.experiment_name="${RUN_NAME}"
  outputs.base_dir="${REPO}/runs"
  outputs.run_dir="${RUN_ROOT}/run"
  predict.checkpoint_path="${CHECKPOINT}"
  predict.output_csv=predictions.csv
  predict.flow_sample_count="${FLOW_SAMPLE_COUNT:-128}"
)

if [[ -n "${PREDICT_LIMIT_EVENTS:-}" ]]; then
  cmd+=(dataset.limit_events="${PREDICT_LIMIT_EVENTS}")
fi

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
"${cmd[@]}"
test -s "${RUN_ROOT}/run/predictions.csv"
