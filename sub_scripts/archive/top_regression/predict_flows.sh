#!/bin/bash
set -eo pipefail

# ============================================================
# USER SETTINGS
# ============================================================

REPO_DIR="/home/leet/TopTransformer"
CONDA_ENV="TopTransformer"

CONFIG_NAME="top_regression"
EXPERIMENT_NAME="Transformer_TopFlow_9MPartonic"

DEVICE="gpu"                 # cpu is safer for spline sampling; set gpu if wanted
ACCELERATOR="gpu"            # cpu if DEVICE=cpu; use gpu if DEVICE=gpu
DEVICES="1"
PRECISION="32-true"

H5="/data/leet/FFTutorial/atlastohyper/H5Converters/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5"
DATASET_ID="TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k"
CACHE_DIR="/data/leet/TopTransformer/data/.transformer_cache/top_regression/${DATASET_ID}"

CKPT="/home/leet/TopTransformer/training_logs/Transformer_TopFlow_9MPartonic/version_1/checkpoints/167--6.342144.ckpt"

FLOW_SAMPLE_COUNT="128"
SAVE_FLOW_SAMPLES="true"     # true writes flow_samples.npz; set false for faster/smaller output

BATCH_SIZE="2048"
NUM_WORKERS="8"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${REPO_DIR}/results/runs/top_regression/flow_odd_100k_samples_${RUN_STAMP}"
OUTPUT_CSV="predictions_odd_100k.csv"

# ============================================================
# SETUP
# ============================================================

source /home/leet/miniforge3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV}"

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

cd "${REPO_DIR}"
mkdir -p "${RUN_DIR}"

echo "===== Flow prediction ====="
echo "repo=${REPO_DIR}"
echo "run_dir=${RUN_DIR}"
echo "h5=${H5}"
echo "cache_dir=${CACHE_DIR}"
echo "checkpoint=${CKPT}"
echo "device=${DEVICE}"
echo "flow_sample_count=${FLOW_SAMPLE_COUNT}"
echo "save_flow_samples=${SAVE_FLOW_SAMPLES}"
echo

python - <<'PY'
import sys
import torch
import hydra
import lightning
import nflows

print(f"python={sys.executable}")
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"lightning={lightning.__version__}")
print("hydra=OK")
print("nflows=OK")
PY

# ============================================================
# PREDICT
# ============================================================

python TopRegression.py --config-name "${CONFIG_NAME}" hydra.job.chdir=False \
  general.mode=predict \
  general.device="${DEVICE}" \
  logging.train.experiment_name="${EXPERIMENT_NAME}" \
  outputs.run_dir="${RUN_DIR}" \
  model.output_mode=flow \
  dataset.input_h5_path="${H5}" \
  dataset.train_set="${H5}" \
  dataset.predict_set="${H5}" \
  dataset.cache.enabled=true \
  dataset.cache.mode=disk \
  dataset.cache.cache_dir="${CACHE_DIR}" \
  dataset.cache.dataset_id="${DATASET_ID}" \
  dataset.cache.source_h5_path="${H5}" \
  dataset.cache.source_tag="${DATASET_ID}.h5" \
  dataset.cache.rebuild=false \
  dataset.test_batch_size="${BATCH_SIZE}" \
  dataset.predict_num_workers="${NUM_WORKERS}" \
  dataset.test_num_workers="${NUM_WORKERS}" \
  dataset.train_num_workers=0 \
  dataset.val_num_workers=0 \
  trainer.accelerator="${ACCELERATOR}" \
  trainer.devices="${DEVICES}" \
  trainer.precision="${PRECISION}" \
  predict.checkpoint_path="${CKPT}" \
  predict.output_csv="${OUTPUT_CSV}" \
  predict.flow_sample_count="${FLOW_SAMPLE_COUNT}" \
  predict.save_flow_samples="${SAVE_FLOW_SAMPLES}"

# ============================================================
# PLOT
# ============================================================

python TopRegression.py --config-name "${CONFIG_NAME}" hydra.job.chdir=False \
  general.mode=plot \
  outputs.run_dir="${RUN_DIR}" \
  plotting.prediction_csv="${OUTPUT_CSV}"

echo
echo "Prediction CSV:"
echo "${RUN_DIR}/${OUTPUT_CSV}"
echo
echo "Run directory:"
echo "${RUN_DIR}"