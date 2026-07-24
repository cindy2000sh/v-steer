#!/usr/bin/env bash
# Launch the default control_illusion V-Steer experiment (Llama-3.1-8B, standard
# dataset, mode "v", gamma_A=2.5 gamma_B=0.75). Pass a different config path as $1.
#
#   bash scripts/run_control_illusion.sh
#   bash scripts/run_control_illusion.sh control_illusion/configs/llama_standard_v.yaml
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CFG="${1:-control_illusion/configs/llama_standard_v.yaml}"
echo "[run_control_illusion] cfg=${CFG}"
python -m benchmark_launcher --cfg "${CFG}"
