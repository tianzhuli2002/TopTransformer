#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

cd "${REPO}"

cmd=(
  "${PY}" -u TopRegression.py --config-name "${CONFIG_NAME}"
  hydra.job.chdir=false
  general.mode=train
  general.run_name="${RUN_NAME}"
  dataset.input_h5_path="${TRAIN_H5}"
  dataset.train_set="${TRAIN_H5}"
  dataset.predict_set="${PRED_H5}"
  dataset.cache.cache_dir="${CACHE_DIR}"
  logging.train.output_dir="${RUN_ROOT}/training_logs"
  logging.train.experiment_name="${RUN_NAME}"
  outputs.base_dir="${REPO}/runs"
  outputs.run_dir="${RUN_ROOT}/run"
)

if [[ -n "${LIMIT_EVENTS:-}" ]]; then
  cmd+=(dataset.limit_events="${LIMIT_EVENTS}")
fi
if [[ -n "${MAX_EPOCHS:-}" ]]; then
  cmd+=(train.n_epochs="${MAX_EPOCHS}")
fi
if [[ "$#" -gt 0 ]]; then
  cmd+=("$@")
fi

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
