#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

tasks="${TASKS:-scar edema}"
for task in ${tasks}; do
  case "${task}" in
    scar)
      nnUNetv2_plan_and_preprocess -d "${SCAR_CASCADE_ID}" -c "${CONFIGURATION}" --verify_dataset_integrity -np "${NUM_PROCESSES}"
      python "${CASCADE_DIR}/python/copy_splits.py" \
        --source "${nnUNet_preprocessed}/${SCAR_OLD_NAME}/splits_final.json" \
        --target "${nnUNet_preprocessed}/${SCAR_CASCADE_NAME}/splits_final.json"
      ;;
    edema)
      nnUNetv2_plan_and_preprocess -d "${EDEMA_CASCADE_ID}" -c "${CONFIGURATION}" --verify_dataset_integrity -np "${NUM_PROCESSES}"
      python "${CASCADE_DIR}/python/copy_splits.py" \
        --source "${nnUNet_preprocessed}/${EDEMA_OLD_NAME}/splits_final.json" \
        --target "${nnUNet_preprocessed}/${EDEMA_CASCADE_NAME}/splits_final.json"
      ;;
    *)
      echo "Unknown task: ${task}" >&2
      exit 2
      ;;
  esac
done
