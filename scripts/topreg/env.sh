#!/usr/bin/env bash

export REPO="${REPO:-/home/leet/TopTransformer}"
export PY="${PY:-/home/leet/miniforge3/envs/TopTransformer/bin/python}"

unset PYTHONPATH
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

export CONFIG_NAME="${CONFIG_NAME:-topreg_flow_mmd}"
export RUN_NAME="${RUN_NAME:-${CONFIG_NAME}}"
export RUN_ROOT="${RUN_ROOT:-${REPO}/runs/${RUN_NAME}}"
export TRAIN_H5="${TRAIN_H5:-/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_even.h5}"
export PRED_H5="${PRED_H5:-/data/leet/TopTransformer/data/TtbarDilepton_TopRegression_partonic_truth_9M_odd_100k.h5}"
export CACHE_DIR="${CACHE_DIR:-/data/leet/TopTransformer/data/.transformer_cache/${RUN_NAME}}"

mkdir -p "${RUN_ROOT}/run" "${RUN_ROOT}/training_logs"
