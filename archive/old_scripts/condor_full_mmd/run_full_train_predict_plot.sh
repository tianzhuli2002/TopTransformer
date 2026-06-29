#!/usr/bin/env bash
set -eo pipefail

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/home/leet/TopTransformer
PY=/home/leet/miniforge3/envs/TopTransformer/bin/python

CONFIG_NAME=top_regression_system_logdelta_mmd_full_safe_condor
RUN_NAME=top_regression_system_logdelta_mmd_full_safe_condor

TRAIN_H5=${TRAIN_H5:-/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5}
PRED_H5=${PRED_H5:-/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}

RUN_ROOT=${RUN_ROOT:-${REPO}/runs/${RUN_NAME}}
TRAIN_LOG_DIR=${TRAIN_LOG_DIR:-${RUN_ROOT}/training_logs}
RUN_DIR=${RUN_DIR:-${RUN_ROOT}/run}
CACHE_DIR=${CACHE_DIR:-/data/leet/TopTransformer/data/.transformer_cache/${RUN_NAME}}

mkdir -p "${RUN_ROOT}" "${TRAIN_LOG_DIR}" "${RUN_DIR}" "${CACHE_DIR}"

cd "${REPO}"

echo "===== environment ====="
hostname
date
pwd
echo "PY=${PY}"
"${PY}" -V
echo "TRAIN_H5=${TRAIN_H5}"
echo "PRED_H5=${PRED_H5}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "CACHE_DIR=${CACHE_DIR}"

if [[ ! -f "${TRAIN_H5}" ]]; then
  echo "ERROR: missing TRAIN_H5=${TRAIN_H5}" >&2
  exit 10
fi

if [[ ! -f "${PRED_H5}" ]]; then
  echo "ERROR: missing PRED_H5=${PRED_H5}" >&2
  exit 11
fi

echo "===== clean import check ====="
"${PY}" - <<'PY'
import sys
print("python", sys.executable)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
try:
    import typing_extensions
    print("typing_extensions", typing_extensions.__file__)
    assert "/cvmfs/atlas" not in typing_extensions.__file__
except Exception as exc:
    print("typing_extensions_check_failed", repr(exc))
    raise
PY

echo "===== train ====="
"${PY}" -u TopRegression.py \
  --config-name "${CONFIG_NAME}" \
  dataset.input_h5_path="${TRAIN_H5}" \
  dataset.train_set="${TRAIN_H5}" \
  dataset.predict_set="${PRED_H5}" \
  dataset.limit_events=null \
  dataset.cache.cache_dir="${CACHE_DIR}" \
  logging.train.output_dir="${TRAIN_LOG_DIR}" \
  logging.train.experiment_name="${RUN_NAME}" \
  outputs.run_dir="${RUN_DIR}" \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  trainer.precision=32-true \
  dataset.train_num_workers=0 \
  dataset.val_num_workers=0 \
  dataset.test_num_workers=0 \
  dataset.predict_num_workers=0

echo "===== find checkpoint ====="
CKPT=$(find "${TRAIN_LOG_DIR}" -name "*.ckpt" -type f | sort | tail -n 1)

if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  echo "ERROR: no checkpoint found under ${TRAIN_LOG_DIR}" >&2
  find "${TRAIN_LOG_DIR}" -maxdepth 5 -type f | sort | tail -n 200
  exit 20
fi

echo "Using checkpoint: ${CKPT}"
echo "${CKPT}" > "${RUN_ROOT}/best_checkpoint.txt"

echo "===== predict ====="
"${PY}" -u TopRegression.py \
  --config-name "${CONFIG_NAME}" \
  general.mode=predict \
  dataset.input_h5_path="${PRED_H5}" \
  dataset.predict_set="${PRED_H5}" \
  dataset.limit_events=100000 \
  dataset.cache.cache_dir="${CACHE_DIR}_predict" \
  logging.train.output_dir="${TRAIN_LOG_DIR}" \
  logging.train.experiment_name="${RUN_NAME}" \
  outputs.run_dir="${RUN_DIR}" \
  predict.checkpoint_path="${CKPT}" \
  predict.output_csv="${RUN_DIR}/predictions.csv" \
  predict.flow_sample_count=128 \
  predict.mttbar_summary=sample_mean \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  trainer.precision=32-true \
  dataset.predict_num_workers=0

echo "===== plot ====="
"${PY}" -u TopRegression.py \
  --config-name "${CONFIG_NAME}" \
  general.mode=plot \
  outputs.run_dir="${RUN_DIR}" \
  plotting.prediction_csv="${RUN_DIR}/predictions.csv" \
  plotting.output_dir="${RUN_DIR}/plots" \
  plotting.make_png=true

echo "===== done ====="
date
echo "DONE" > "${RUN_ROOT}/DONE.txt"
