#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

tta_args=()
if [ "${DISABLE_TTA:-0}" = "1" ]; then
  tta_args+=(--disable_tta)
fi

predict_prior() {
  local input_dir="$1"
  local output_dir="$2"
  local dataset_id="$3"
  rm -rf "${output_dir}"
  nnUNetv2_predict \
    -i "${input_dir}" \
    -o "${output_dir}" \
    -d "${dataset_id}" \
    -c "${CONFIGURATION}" \
    -tr "${TRAINER}" \
    -p "${PLANS}" \
    -f ${FOLDS} \
    -chk "${CHECKPOINT}" \
    --save_probabilities \
    "${tta_args[@]}"
}

tasks="${TASKS:-scar edema}"
for task in ${tasks}; do
  case "${task}" in
    scar)
      predict_prior "${SCAR_OLD_RAW}/imagesTr" "${SCAR_PRIOR_SOURCE_TR}" "${SCAR_PRIOR_ID}"
      predict_prior "${SCAR_OLD_RAW}/imagesTs" "${SCAR_PRIOR_SOURCE_TS}" "${SCAR_PRIOR_ID}"
      ;;
    edema)
      predict_prior "${EDEMA_OLD_RAW}/imagesTr" "${EDEMA_PRIOR_SOURCE_TR}" "${EDEMA_PRIOR_ID}"
      predict_prior "${EDEMA_OLD_RAW}/imagesTs" "${EDEMA_PRIOR_SOURCE_TS}" "${EDEMA_PRIOR_ID}"
      ;;
    *)
      echo "Unknown task: ${task}" >&2
      exit 2
      ;;
  esac
done
