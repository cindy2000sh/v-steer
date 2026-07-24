#!/usr/bin/env bash
# Shared setup for the launch scripts: resolve the repo root relative to this
# file and put the top-level modules + control_illusion/code on PYTHONPATH.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/control_illusion/code${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
