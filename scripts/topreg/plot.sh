#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

cd "${REPO}"

PREDICTION_CSV="${PREDICTION_CSV:-${RUN_ROOT}/run/predictions.csv}"
PLOT_DIR="${PLOT_DIR:-${RUN_ROOT}/run/plots}"

[[ -s "${PREDICTION_CSV}" ]] || { echo "Prediction CSV not found: ${PREDICTION_CSV}" >&2; exit 1; }
mkdir -p "${PLOT_DIR}"

cmd=(
  "${PY}" -u TopRegression.py --config-name "${CONFIG_NAME}"
  hydra.job.chdir=false
  general.mode=plot
  general.run_name="${RUN_NAME}"
  outputs.base_dir="${REPO}/runs"
  outputs.run_dir="${RUN_ROOT}/run"
  plotting.prediction_csv="${PREDICTION_CSV}"
  plotting.output_dir="${PLOT_DIR}"
)

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'
exec "${cmd[@]}"
