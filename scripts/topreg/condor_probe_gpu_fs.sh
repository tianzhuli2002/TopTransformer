#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

hostname
date
nvidia-smi

test -d "${REPO}"
test -r "${TRAIN_H5}"
test -r "${PRED_H5}"

"${PY}" - <<'PY'
from pathlib import Path
import typing_extensions
import torch

typing_path = Path(getattr(typing_extensions, "__file__", ""))
print("typing_extensions:", typing_path)
if "/cvmfs/atlas" in str(typing_path):
    raise SystemExit("typing_extensions came from /cvmfs/atlas")
print("python_cuda_available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is false")
PY

echo PROBE_OK
