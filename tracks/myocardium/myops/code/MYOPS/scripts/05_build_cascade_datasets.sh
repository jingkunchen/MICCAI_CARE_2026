#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

clean_args=()
if [ "${CLEAN:-0}" = "1" ]; then
  clean_args+=(--clean)
fi

tasks="${TASKS:-scar edema}"
for task in ${tasks}; do
  case "${task}" in
    scar)
      python "${CASCADE_DIR}/python/build_cascade_dataset.py" \
        --source-dir "${SCAR_OLD_RAW}" \
        --output-dir "${SCAR_CASCADE_RAW}" \
        --train-prior-dir "${SCAR_PRIOR_SOURCE_TR}" \
        --test-prior-dir "${SCAR_PRIOR_SOURCE_TS}" \
        --workers "${NUM_PROCESSES}" \
        "${clean_args[@]}"
      ;;
    edema)
      python "${CASCADE_DIR}/python/build_cascade_dataset.py" \
        --source-dir "${EDEMA_OLD_RAW}" \
        --output-dir "${EDEMA_CASCADE_RAW}" \
        --train-prior-dir "${EDEMA_PRIOR_SOURCE_TR}" \
        --test-prior-dir "${EDEMA_PRIOR_SOURCE_TS}" \
        --workers "${NUM_PROCESSES}" \
        "${clean_args[@]}"
      ;;
    *)
      echo "Unknown task: ${task}" >&2
      exit 2
      ;;
  esac
done
