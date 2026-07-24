#!/usr/bin/env bash
# Launch the default V-Steer run on the IHEval benchmark (Llama-3.1-8B,
# gamma_A=2.5 gamma_B=0.75). Runs all 25 task settings across rule-following,
# safety, task-execution, and tool-use, then prints a summary table.
#
#   bash scripts/run_iheval.sh          # full run (all examples)
#   bash scripts/run_iheval.sh 5        # smoke test: 5 examples per task
#
# Other overrides (env vars): IHEVAL_MODEL, IHEVAL_GAMMA_A, IHEVAL_GAMMA_B,
# IHEVAL_MAX_NEW_TOKENS, IHEVAL_IPP.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [ "${1:-}" != "" ]; then
    export IHEVAL_N="$1"
    echo "[run_iheval] IHEVAL_N=${IHEVAL_N} (examples per task)"
fi

python ih_eval/run_v_steering.py
