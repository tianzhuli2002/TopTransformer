#!/bin/bash
set -eo pipefail

export PYTHONUNBUFFERED=1

# ============================================================
# User configuration
# ============================================================

REPO_DIR="${REPO_DIR:-/home/leet/TopTransformer}"
CONDA_ENV="${CONDA_ENV:-TopTransformer}"
CONDA_SH="${CONDA_SH:-/home/leet/miniforge3/etc/profile.d/conda.sh}"

H5_PATH="${1:-}"
DATASET_ID="${2:-}"
CACHE_REBUILD="${3:-true}"

if [[ -z "${H5_PATH}" ]]; then
  echo "ERROR: Missing H5_PATH argument."
  echo "Usage: cache_top_regression_dataset.sh /path/to/file.h5 dataset_id true|false"
  exit 2
fi

if [[ ! -f "${H5_PATH}" ]]; then
  echo "ERROR: H5 file does not exist: ${H5_PATH}"
  exit 3
fi

if [[ -z "${DATASET_ID}" ]]; then
  DATASET_ID="$(basename "${H5_PATH}" .h5)"
fi

DATA_DIR="$(dirname "${H5_PATH}")"
PERSISTENT_CACHE_DIR="${DATA_DIR}/.transformer_cache/top_regression/${DATASET_ID}"

JOB_ID="${CONDOR_JOB_ID:-${CLUSTER:-manual_$$}}"
SCRATCH_BASE="${_CONDOR_SCRATCH_DIR:-/tmp/${USER}/top_regression_cache_${JOB_ID}}"
SCRATCH_CACHE_DIR="${SCRATCH_BASE}/cache/top_regression/${DATASET_ID}"

mkdir -p "${PERSISTENT_CACHE_DIR}" "${SCRATCH_CACHE_DIR}"

# ============================================================
# Environment setup
# ============================================================

echo "===== Setting up environment ====="

if [[ ! -f "${CONDA_SH}" ]]; then
  echo "ERROR: could not find conda setup script: ${CONDA_SH}" >&2
  exit 4
fi

source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

# Important on older worker nodes: prefer conda libstdc++.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${REPO_DIR}"

echo "Python: $(which python)"
python --version

python - <<'PY'
import sys
print(f"python_executable={sys.executable}")

import hydra
import omegaconf
import torch
import lightning
import h5py

print("hydra=OK")
print("omegaconf=OK")
print(f"torch={torch.__version__}")
print(f"lightning={lightning.__version__}")
print(f"h5py={h5py.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")

try:
    import nflows
    print("nflows=OK")
except Exception as exc:
    print(f"nflows_import_failed={exc}")
PY

# ============================================================
# Job summary
# ============================================================

echo
echo "===== START cache build $(date) ====="
echo "host=$(hostname)"
echo "repo=${REPO_DIR}"
echo "conda_env=${CONDA_ENV}"
echo "python=$(which python)"
echo "h5=${H5_PATH}"
echo "dataset_id=${DATASET_ID}"
echo "cache_rebuild=${CACHE_REBUILD}"
echo "persistent_cache_dir=${PERSISTENT_CACHE_DIR}"
echo "scratch_cache_dir=${SCRATCH_CACHE_DIR}"
echo "condor_scratch=${_CONDOR_SCRATCH_DIR:-unset}"

echo
echo "===== Disk/memory before ====="
df -h "${DATA_DIR}" || true
df -h "${SCRATCH_BASE}" || true
free -h || true

echo
echo "===== Existing persistent cache ====="
du -sh "${PERSISTENT_CACHE_DIR}" 2>/dev/null || true
find "${PERSISTENT_CACHE_DIR}" -maxdepth 1 -type f | wc -l || true
find "${PERSISTENT_CACHE_DIR}" -maxdepth 1 -type f | sort | tail -n 20 || true

echo
echo "===== Sync persistent cache to scratch ====="
rsync -ah --info=progress2 "${PERSISTENT_CACHE_DIR}/" "${SCRATCH_CACHE_DIR}/" || true

# ============================================================
# Build cache
# ============================================================

echo
echo "===== Running TopRegression cache mode ====="

python -u TopRegression.py \
  --config-name top_regression \
  hydra.job.chdir=False \
  general.mode=cache \
  dataset.input_h5_path="${H5_PATH}" \
  dataset.predict_set="${H5_PATH}" \
  dataset.target.training_parameterisation=cartesian_logm \
  dataset.target.output_dim=8 \
  dataset.cache.enabled=true \
  dataset.cache.mode=disk \
  dataset.cache.cache_dir="${SCRATCH_CACHE_DIR}" \
  dataset.cache.dataset_id="${DATASET_ID}" \
  dataset.cache.source_h5_path="${H5_PATH}" \
  dataset.cache.rebuild="${CACHE_REBUILD}"

echo
echo "===== Cache build completed; scratch cache contents ====="
du -sh "${SCRATCH_CACHE_DIR}" || true
find "${SCRATCH_CACHE_DIR}" -maxdepth 1 -type f | wc -l || true
find "${SCRATCH_CACHE_DIR}" -maxdepth 1 -type f | sort | tail -n 30 || true

echo
echo "===== Validate JSON manifests ====="
find "${SCRATCH_CACHE_DIR}" -maxdepth 1 -name "*.json" -print0 | while IFS= read -r -d '' manifest; do
  echo "validating ${manifest}"
  python -m json.tool "${manifest}" >/dev/null
done

echo
echo "===== Sync scratch cache back to persistent ====="
rsync -ah --info=progress2 "${SCRATCH_CACHE_DIR}/" "${PERSISTENT_CACHE_DIR}/"

echo
echo "===== Final persistent cache ====="
du -sh "${PERSISTENT_CACHE_DIR}" || true
find "${PERSISTENT_CACHE_DIR}" -maxdepth 1 -type f | wc -l || true
find "${PERSISTENT_CACHE_DIR}" -maxdepth 1 -type f | sort | tail -n 30 || true

echo
echo "===== Disk/memory after ====="
df -h "${DATA_DIR}" || true
df -h "${SCRATCH_BASE}" || true
free -h || true

echo
echo "===== END cache build $(date) ====="