#!/usr/bin/env bash
# Run offline source checks, then optionally an online SearchQA smoke.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
"${PYTHON:-python3}" "${ROOT}/scripts/doctor.py"
"${PYTHON:-python3}" "${ROOT}/examples/build_toy_library.py" --output "${ROOT}/outputs/toy_library" --force
if [[ "${1:-}" == "--online" ]]; then
  shift
  exec bash "${ROOT}/scripts/run_searchqa.sh" \
    --config "${ROOT}/configs/quickstart/searchqa.yaml" --smoke --num_epochs 1 "$@"
fi
