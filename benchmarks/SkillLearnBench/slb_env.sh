#!/usr/bin/env bash
# Execute one SkillLearnBench command with repository-local configuration.
set -euo pipefail
SLB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SLB_ROOT}/../.." && pwd)"

if [[ -f "${REPO_ROOT}/.env" ]]; then
  while IFS= read -r line; do
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "${line}" || "${line}" == \#* || "${line}" != *=* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    value="${value%\"}"; value="${value#\"}"
    value="${value%\'}"; value="${value#\'}"
    if [[ "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && [[ -z "${!key+x}" ]]; then
      export "${key}=${value}"
    fi
  done < "${REPO_ROOT}/.env"
fi

export OPENAI_BASE_URL="${EVOMOSKILL_OPTIMIZER_BASE_URL:-${OPENAI_BASE_URL:-https://api.openai.com/v1}}"
export OPENAI_API_KEY="${EVOMOSKILL_OPTIMIZER_API_KEY:-${OPENAI_API_KEY:-}}"
export PYTHONPATH="${SLB_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}"
cd "${SLB_ROOT}"
exec "$@"
