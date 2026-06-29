#!/usr/bin/env bash
#SBATCH --job-name=topreg_full
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/topreg_full.%j.out
#SBATCH --error=logs/topreg_full.%j.err

set -eo pipefail

if [[ -n "${SLURM_PARTITION:-}" ]]; then
  echo "Submit with: sbatch -p ${SLURM_PARTITION} scripts/topreg/slurm_full.sbatch"
fi

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

cd /home/leet/TopTransformer
exec scripts/topreg/train_predict_plot.sh
