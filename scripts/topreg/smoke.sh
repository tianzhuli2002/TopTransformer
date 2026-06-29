#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONFIG_NAME="${CONFIG_NAME:-topreg_flow_mmd}"
export RUN_NAME="${RUN_NAME:-smoke_${CONFIG_NAME}}"
export LIMIT_EVENTS="${LIMIT_EVENTS:-10000}"
export MAX_EPOCHS="${MAX_EPOCHS:-1}"
export CACHE_DIR="${CACHE_DIR:-/data/leet/TopTransformer/data/.transformer_cache/${RUN_NAME}}"
source "${SCRIPT_DIR}/env.sh"

"${SCRIPT_DIR}/train.sh" trainer.num_sanity_val_steps=0

if [[ "${SMOKE_PREDICT:-0}" == "1" ]]; then
  export PREDICT_LIMIT_EVENTS="${PREDICT_LIMIT_EVENTS:-10000}"
  "${SCRIPT_DIR}/predict.sh"
  "${SCRIPT_DIR}/plot.sh"
fi
