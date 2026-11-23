#!/usr/bin/env bash
# Evaluate an explicitly supplied EvoMoSkill library without modifying it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="${1:?usage: eval_frozen.sh <benchmark> <library-dir> [extra eval options]}"
LIB_DIR="${2:?usage: eval_frozen.sh <benchmark> <library-dir> [extra eval options]}"
shift 2
if [[ ! -f "${LIB_DIR}/library.json" ]]; then
  printf 'Library not found: %s\n' "${LIB_DIR}" >&2
  exit 2
fi
case "${BENCH}" in
  alfworld) MAX_STEPS=50 ;;
  scienceworld) MAX_STEPS=40 ;;
  searchqa|spreadsheetbench) MAX_STEPS=1 ;;
  *) printf 'Unknown benchmark: %s\n' "${BENCH}" >&2; exit 2 ;;
esac
MAX_TOKENS="${EVOMOSKILL_EVAL_MAX_TOKENS:-16384}"
MAX_STEPS="${EVOMOSKILL_EVAL_MAX_STEPS:-${MAX_STEPS}}"
TRIALS="${EVOMOSKILL_EVAL_TRIALS:-1}"
export TARGET_QWEN_CHAT_MAX_TOKENS="${MAX_TOKENS}"
ARGS=(
  --bench "${BENCH}" --lib_dir "${LIB_DIR}"
  --out_root "${EVOMOSKILL_OUT_ROOT:-${PWD}/outputs/eval_${BENCH}_$(basename "${LIB_DIR}")}"
  --conditions evomoskill --workers "${EVOMOSKILL_WORKERS:-16}"
  --eval_trials "${TRIALS}"
)
LOAD_RUN_CONFIG=0
for ARG in "$@"; do
  if [[ "${ARG}" == "--load_run_config" ]]; then LOAD_RUN_CONFIG=1; fi
done
if [[ "${LOAD_RUN_CONFIG}" == 0 || -n "${EVOMOSKILL_EVAL_MAX_STEPS:-}" ]]; then
  ARGS+=(--max_steps "${MAX_STEPS}")
fi
if [[ "${LOAD_RUN_CONFIG}" == 0 || -n "${EVOMOSKILL_EVAL_MAX_TOKENS:-}" ]]; then
  ARGS+=(--max_tokens "${MAX_TOKENS}")
fi
if [[ -n "${EVOMOSKILL_SPLIT_DIR:-}" ]]; then ARGS+=(--unseen_split "${EVOMOSKILL_SPLIT_DIR}"); fi
if [[ -n "${EVOMOSKILL_SB_DATA_ROOT:-}" ]]; then ARGS+=(--sb_data_root "${EVOMOSKILL_SB_DATA_ROOT}"); fi
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
exec "${PYTHON:-python3}" "${ROOT}/scripts/eval_evomoskill.py" "${ARGS[@]}" "$@"
