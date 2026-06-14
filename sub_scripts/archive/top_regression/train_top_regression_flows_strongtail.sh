#!/bin/bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONFIG_NAME="${CONFIG_NAME:-top_regression_cartesian_flow_full_strongtail}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-Transformer_TopFlow_FullStrongTail_CartesianLogM}"
export BUILD_CACHE_IF_MISSING="${BUILD_CACHE_IF_MISSING:-true}"
export FORCE_CACHE_REBUILD="${FORCE_CACHE_REBUILD:-false}"
export USE_SCRATCH_CACHE="${USE_SCRATCH_CACHE:-true}"
export PREDICT_ON_ODD="${PREDICT_ON_ODD:-true}"
export FLOW_SAMPLE_COUNT="${FLOW_SAMPLE_COUNT:-128}"
export SAVE_FLOW_SAMPLES="${SAVE_FLOW_SAMPLES:-false}"

# Leave diagnostic/model overrides empty by default so the YAML config controls them.
export AUX_MTTBAR_ENABLED="${AUX_MTTBAR_ENABLED:-}"
export AUX_MTTBAR_LOSS_WEIGHT="${AUX_MTTBAR_LOSS_WEIGHT:-}"
export NLL_WEIGHTING_ENABLED="${NLL_WEIGHTING_ENABLED:-}"
export NLL_WEIGHTING_ALPHA="${NLL_WEIGHTING_ALPHA:-}"
export NLL_WEIGHTING_MAX_WEIGHT="${NLL_WEIGHTING_MAX_WEIGHT:-}"
export PREDICT_MTTBAR_SUMMARY="${PREDICT_MTTBAR_SUMMARY:-}"

exec bash "${SCRIPT_DIR}/train_top_regression_flows.sh"
