#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

tasks="${TASKS:-scar edema}"
for task in ${tasks}; do
  case "${task}" in
    scar)
      nnUNetv2_train "${SCAR_CASCADE_ID}" "${CONFIGURATION}" "${FOLDS}" -tr "${TRAINER}" -p "${PLANS}"
      ;;
    edema)
      nnUNetv2_train "${EDEMA_CASCADE_ID}" "${CONFIGURATION}" "${FOLDS}" -tr "${TRAINER}" -p "${PLANS}"
      ;;
    *)
      echo "Unknown task: ${task}" >&2
      exit 2
      ;;
  esac
done
