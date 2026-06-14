#!/usr/bin/env bash
set -euo pipefail

cd /home/leet/TopTransformer

CONFIG_NAME="${CONFIG_NAME:-top_regression_cartesian_flow_base}"
DEVICE="${DEVICE:-gpu}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
LIMIT_EVENTS="${LIMIT_EVENTS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

ARGS=(
  --config-name "${CONFIG_NAME}"
  hydra.job.chdir=False
  general.mode=train
  general.device="${DEVICE}"
  trainer.accelerator="${ACCELERATOR}"
  trainer.devices="${DEVICES}"
  dataset.cache.enabled=true
  dataset.cache.naming=simple
  dataset.cache.cache_dir=null
  dataset.cache.force_reload=false
  dataset.cache.rebuild=false
)

if [[ -n "${LIMIT_EVENTS}" ]]; then
  ARGS+=(dataset.limit_events="${LIMIT_EVENTS}")
fi

# shellcheck disable=SC2086
conda run -n TopTransformer python -u TopRegression.py "${ARGS[@]}" ${EXTRA_ARGS}
