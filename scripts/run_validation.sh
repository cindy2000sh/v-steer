#!/usr/bin/env bash
# Launch the default validation V-Steer experiment (Llama-3.1-8B, hard-coded
# system/user conflicts, mode "v"). Pass a different config path as $1.
#
#   bash scripts/run_validation.sh
#   bash scripts/run_validation.sh validation/configs/llama_validation_v.yaml
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CFG="${1:-validation/configs/llama_validation_v.yaml}"
echo "[run_validation] cfg=${CFG}"
python -m benchmark_launcher --cfg "${CFG}"
