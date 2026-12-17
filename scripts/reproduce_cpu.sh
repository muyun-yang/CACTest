#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SLLM_PYTHON="${SLLM_PYTHON:-python3}"
if [[ -f self_consistency/scripts/analyze_sc_diagnostics.py ]]; then
  sc_dir=self_consistency
elif [[ -f code_snapshots/self_consistency/scripts/analyze_sc_diagnostics.py ]]; then
  sc_dir=code_snapshots/self_consistency
else
  echo 'Initialize the self_consistency submodule, or use the complete local source-snapshot package.' >&2
  exit 2
fi
case "${1:-diagnostics}" in
  diagnostics)
    exec "$SLLM_PYTHON" "$sc_dir/scripts/analyze_sc_diagnostics.py" \
      --output-dir results/reproduced_sc_diagnostics
    ;;
  token-replay)
    exec "$SLLM_PYTHON" "$sc_dir/scripts/replay_sc_evidence.py" \
      --root "$sc_dir/results/team_train200_sc/evidence"
    ;;
  *) echo 'Usage: bash scripts/reproduce_cpu.sh [diagnostics|token-replay]' >&2; exit 2 ;;
esac
