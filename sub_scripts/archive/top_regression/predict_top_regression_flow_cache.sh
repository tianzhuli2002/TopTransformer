#!/bin/bash
set -eo pipefail

export PYTHONUNBUFFERED=1

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
H5_PATH="${H5_PATH:-/data/leet/FFTutorial/atlastohyper/H5Converters/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}"
DATASET_ID="${DATASET_ID:-$(basename "${H5_PATH}" .h5)}"
SCRATCH_BASE="${SCRATCH_BASE:-${_CONDOR_SCRATCH_DIR:-/tmp/${USER}/top_regression_flow_predict}}"
PERSISTENT_CACHE_DIR="${PERSISTENT_CACHE_DIR:-$(dirname "${H5_PATH}")/.transformer_cache/top_regression}"
SCRATCH_CACHE_DIR="${SCRATCH_BASE}/cache/top_regression/${DATASET_ID}"
RUN_DIR="${RUN_DIR:-${REPO_DIR}/results/runs/top_regression/flow_${DATASET_ID}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_CSV="${OUTPUT_CSV:-predictions.csv}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to a .ckpt file or checkpoint directory}"
FLOW_SAMPLE_COUNT="${FLOW_SAMPLE_COUNT:-128}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-1024}"
PREDICT_NUM_WORKERS="${PREDICT_NUM_WORKERS:-2}"

echo "host=$(hostname)"
echo "date=$(date)"
echo "scratch=${SCRATCH_BASE}"
echo "cuda_visible=${CUDA_VISIBLE_DEVICES:-unset}"
free -h || true
df -h "${SCRATCH_BASE}" "$(dirname "${H5_PATH}")" || true

mkdir -p "${SCRATCH_CACHE_DIR}" "${PERSISTENT_CACHE_DIR}" "${RUN_DIR}"
if find "${PERSISTENT_CACHE_DIR}" -mindepth 1 -print -quit | grep -q .; then
  rsync -a "${PERSISTENT_CACHE_DIR}/" "${SCRATCH_CACHE_DIR}/"
fi

cd "${REPO_DIR}"

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not visible for this GPU prediction job")
print(f"cuda_device_count={torch.cuda.device_count()}")
print(f"cuda_device={torch.cuda.get_device_name(0)}")
PY

python -u TopRegression.py \
  --config-name top_regression \
  hydra.job.chdir=False \
  general.mode=predict \
  general.device=gpu \
  model.output_mode=flow \
  dataset.input_h5_path="${H5_PATH}" \
  dataset.predict_set="${H5_PATH}" \
  dataset.cache.enabled=true \
  dataset.cache.mode=disk \
  dataset.cache.cache_dir="${SCRATCH_CACHE_DIR}" \
  dataset.cache.dataset_id="${DATASET_ID}" \
  dataset.cache.source_h5_path="${H5_PATH}" \
  dataset.cache.rebuild=false \
  dataset.test_batch_size="${TEST_BATCH_SIZE}" \
  dataset.train_num_workers=0 \
  dataset.val_num_workers=0 \
  dataset.test_num_workers="${PREDICT_NUM_WORKERS}" \
  dataset.predict_num_workers="${PREDICT_NUM_WORKERS}" \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  trainer.precision=32-true \
  predict.checkpoint_path="${CHECKPOINT_PATH}" \
  predict.output_csv="${OUTPUT_CSV}" \
  predict.flow_sample_count="${FLOW_SAMPLE_COUNT}" \
  predict.save_flow_samples=false \
  outputs.run_dir="${RUN_DIR}"

rsync -a "${SCRATCH_CACHE_DIR}/" "${PERSISTENT_CACHE_DIR}/"
find "${PERSISTENT_CACHE_DIR}" -maxdepth 1 -type f | wc -l
du -sh "${PERSISTENT_CACHE_DIR}" || true
