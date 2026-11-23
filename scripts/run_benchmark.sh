#!/usr/bin/env bash
# Generic EvoMoSkill training launcher. Additional arguments are forwarded.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="${1:?usage: run_benchmark.sh <alfworld|scienceworld|searchqa|spreadsheetbench> [args...]}"
shift
case "${BENCH}" in
  alfworld) DEFAULT_CONFIG="paper/alfworld.yaml" ;;
  scienceworld) DEFAULT_CONFIG="paper/scienceworld.yaml" ;;
  searchqa) DEFAULT_CONFIG="paper/searchqa.yaml" ;;
  spreadsheetbench) DEFAULT_CONFIG="paper/spreadsheetbench.yaml" ;;
  *) printf 'Unknown benchmark: %s\n' "${BENCH}" >&2; exit 2 ;;
esac
CONFIG="${EVOMOSKILL_CONFIG:-${ROOT}/configs/${DEFAULT_CONFIG}}"
ARGS=(--config "${CONFIG}" --bench "${BENCH}")
if [[ -n "${EVOMOSKILL_SPLIT_DIR:-}" ]]; then ARGS+=(--split_dir "${EVOMOSKILL_SPLIT_DIR}"); fi
if [[ -n "${EVOMOSKILL_OUT_ROOT:-}" ]]; then ARGS+=(--out_root "${EVOMOSKILL_OUT_ROOT}"); fi
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
exec "${PYTHON:-python3}" "${ROOT}/scripts/train_evomoskill.py" "${ARGS[@]}" "$@"
