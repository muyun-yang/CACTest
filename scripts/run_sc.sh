#!/usr/bin/env bash
# One budget per invocation. Default previews, without submitting a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
SLLM_PYTHON="${SLLM_PYTHON:-python3}"
budget="${1:-4096}"
samples="${2:-2}"
mode="${3:---plan-only}"
case "$budget" in 1024|2048|4096) ;; *) echo 'Budget must be 1024, 2048 or 4096' >&2; exit 2;; esac
case "$samples" in 1|2) ;; *) echo 'Samples must be 1 or 2; N=1 follow-up is not yet measured' >&2; exit 2;; esac
case "$mode" in --plan-only|--submit) ;; *) echo 'Choose --plan-only or --submit' >&2; exit 2;; esac
if [[ -f self_consistency/scripts/modal_sc_team.py ]]; then
  cd self_consistency
elif [[ -f code_snapshots/self_consistency/scripts/modal_sc_team.py ]]; then
  cd code_snapshots/self_consistency
else
  echo 'Initialize the SC submodule or use the full local snapshot package.' >&2; exit 2
fi
export MODAL_SC_GPU=L40S
args=(--total-budget "$budget" --num-samples "$samples" --batch-size 2 --seed 42)
if [[ "$mode" == --submit ]]; then
  exec "$SLLM_PYTHON" -m modal run --detach scripts/modal_sc_team.py "${args[@]}"
fi
exec "$SLLM_PYTHON" -m modal run scripts/modal_sc_team.py "${args[@]}" --plan-only
