#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

"${SCRIPT_DIR}/train.sh"
"${SCRIPT_DIR}/predict.sh"

CHECKPOINT_PATH="$(find "${RUN_ROOT}/training_logs" -type f -name '*.ckpt' ! -name 'last.ckpt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
if [[ -z "${CHECKPOINT_PATH}" ]]; then
  CHECKPOINT_PATH="$(find "${RUN_ROOT}/training_logs" -type f -name '*.ckpt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
fi
[[ -n "${CHECKPOINT_PATH}" ]] || { echo "No checkpoint found after training." >&2; exit 1; }
printf '%s\n' "${CHECKPOINT_PATH}" > "${RUN_ROOT}/best_checkpoint.txt"

"${SCRIPT_DIR}/plot.sh"
date -Is > "${RUN_ROOT}/DONE.txt"
