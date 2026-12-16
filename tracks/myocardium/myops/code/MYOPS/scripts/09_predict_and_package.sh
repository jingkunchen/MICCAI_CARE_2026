#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

if [ -f "${SELECTED_WEIGHTS_ENV}" ]; then
  # shellcheck disable=SC1090
  source "${SELECTED_WEIGHTS_ENV}"
fi

if [ -e "${WORK_ROOT}" ]; then
  echo "Work directory already exists: ${WORK_ROOT}" >&2
  echo "Set a new RUN_TAG or WORK_ROOT." >&2
  exit 2
fi
mkdir -p "${WORK_ROOT}"

INPUT_WORK="${WORK_ROOT}/inputs"
MAPPING="${WORK_ROOT}/mapping.json"

python "${CASCADE_DIR}/python/prepare_inference_inputs.py" \
  --input-root "${INPUT_ROOT}" \
  --work-dir "${INPUT_WORK}" \
  --mapping "${MAPPING}"

tta_args=()
if [ "${DISABLE_TTA:-0}" = "1" ]; then
  tta_args+=(--disable_tta)
fi

predict() {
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

predict "${INPUT_WORK}/scar_prior" "${WORK_ROOT}/scar_prior_prediction" "${SCAR_PRIOR_ID}"
predict "${INPUT_WORK}/edema_prior" "${WORK_ROOT}/edema_prior_prediction" "${EDEMA_PRIOR_ID}"

python "${CASCADE_DIR}/python/prepare_cascade_inference_inputs.py" \
  --mapping "${MAPPING}" \
  --scar-output-dir "${INPUT_WORK}/scar_cascade" \
  --edema-output-dir "${INPUT_WORK}/edema_cascade" \
  --scar-prior-dir "${WORK_ROOT}/scar_prior_prediction" \
  --edema-prior-dir "${WORK_ROOT}/edema_prior_prediction"

predict "${INPUT_WORK}/scar_old" "${WORK_ROOT}/scar_old_prediction" "${SCAR_OLD_ID}"
predict "${INPUT_WORK}/scar_cascade" "${WORK_ROOT}/scar_cascade_prediction" "${SCAR_CASCADE_ID}"
predict "${INPUT_WORK}/edema_old" "${WORK_ROOT}/edema_old_prediction" "${EDEMA_OLD_ID}"
predict "${INPUT_WORK}/edema_cascade" "${WORK_ROOT}/edema_cascade_prediction" "${EDEMA_CASCADE_ID}"

python "${CASCADE_DIR}/python/weighted_probability_ensemble.py" \
  --old-dir "${WORK_ROOT}/scar_old_prediction" \
  --cascade-dir "${WORK_ROOT}/scar_cascade_prediction" \
  --output-dir "${WORK_ROOT}/scar_ensemble" \
  --cascade-weight "${SCAR_CASCADE_WEIGHT}"

python "${CASCADE_DIR}/python/weighted_probability_ensemble.py" \
  --old-dir "${WORK_ROOT}/edema_old_prediction" \
  --cascade-dir "${WORK_ROOT}/edema_cascade_prediction" \
  --output-dir "${WORK_ROOT}/edema_ensemble" \
  --cascade-weight "${EDEMA_CASCADE_WEIGHT}"

python "${CASCADE_DIR}/python/fuse_predictions.py" \
  --scar-dir "${WORK_ROOT}/scar_ensemble" \
  --edema-dir "${WORK_ROOT}/edema_ensemble" \
  --mapping "${MAPPING}" \
  --output-dir "${WORK_ROOT}/submission"

python "${CASCADE_DIR}/python/package_submission.py" \
  --prediction-dir "${WORK_ROOT}/submission" \
  --zip-path "${ZIP_PATH}" \
  --team-name "${TEAM_NAME}"

printf '%s\n' \
  "SCAR_CASCADE_WEIGHT=${SCAR_CASCADE_WEIGHT}" \
  "EDEMA_CASCADE_WEIGHT=${EDEMA_CASCADE_WEIGHT}" \
  "FOLDS=${FOLDS}" \
  "CHECKPOINT=${CHECKPOINT}" \
  "TTA=$([ "${DISABLE_TTA:-0}" = 1 ] && echo disabled || echo enabled)" \
  > "${WORK_ROOT}/run_configuration.txt"

echo "Submission: ${ZIP_PATH}"
echo "Work root: ${WORK_ROOT}"
