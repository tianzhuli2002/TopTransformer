#!/bin/bash --login
#SBATCH -J TopFlowAll
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH -t 4-0
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail

# Wrapper that runs train, then predict+plot, in one Slurm allocation.

REPO_ROOT="${REPO_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformer}"
CONFIG_NAME="${CONFIG_NAME:-top_regression_system_logdelta_tailaware_full}"
RUN_NAME="${RUN_NAME:-top_regression_system_logdelta_full}"
DATA_ROOT="${DATA_ROOT:-/mnt/iusers01/fatpou01/phy01/w00238tl/scratch/TopTransformerH5s}"
CACHE_DIR="${CACHE_DIR:-${DATA_ROOT}/.transformer_cache/${RUN_NAME}}"
export REPO_ROOT RUN_NAME CONFIG_NAME DATA_ROOT CACHE_DIR

mkdir -p logs

echo "===== TopTransformer tail-aware train + predict + plot ====="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Repo: ${REPO_ROOT}"
echo "Run name: ${RUN_NAME}"
echo "Config: ${CONFIG_NAME}"
echo "Cache dir: ${CACHE_DIR}"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-manual}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"

# The child scripts detect that they are already inside a Slurm allocation.
# They will use srun for the actual Python commands.
bash "${REPO_ROOT}/sub_scripts/top_regression_tailaware_train.slurm"
bash "${REPO_ROOT}/sub_scripts/top_regression_tailaware_predict_plot.slurm"
