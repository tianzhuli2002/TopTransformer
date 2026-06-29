#!/usr/bin/env bash
set -eo pipefail

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

REPO=/home/leet/TopTransformer
PY=/home/leet/miniforge3/envs/TopTransformer/bin/python
TRAIN_H5=/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5
PRED_H5=/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5

echo "===== host ====="
hostname
date
pwd

echo "===== gpu ====="
nvidia-smi || true

echo "===== filesystem ====="
ls -ld /home /home/leet /home/leet/TopTransformer || true
ls -ld /data /data/leet /data/leet/TopTransformer /data/leet/TopTransformer/data || true
ls -lh "$TRAIN_H5" || true
ls -lh "$PRED_H5" || true

echo "===== repo check ====="
cd "$REPO"
pwd
test -f TopRegression.py
test -f "$TRAIN_H5"
test -f "$PRED_H5"

echo "===== python check ====="
"$PY" - <<'PY'
import sys
print("python:", sys.executable)

import typing_extensions
print("typing_extensions:", typing_extensions.__file__)
assert "/cvmfs/atlas" not in typing_extensions.__file__

import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

echo "PROBE_OK"
