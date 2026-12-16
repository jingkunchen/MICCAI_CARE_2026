#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

validate() {
  local dataset_id="$1"
  nnUNetv2_train "${dataset_id}" "${CONFIGURATION}" "${FOLDS}" -tr "${TRAINER}" -p "${PLANS}" --val --val_best --npz
}

validate "${SCAR_OLD_ID}"
validate "${SCAR_CASCADE_ID}"
validate "${EDEMA_OLD_ID}"
validate "${EDEMA_CASCADE_ID}"

python "${CASCADE_DIR}/python/select_validation_weights.py" \
  --scar-old-dir "${SCAR_OLD_MODEL}/fold_${FOLDS}/validation" \
  --scar-cascade-dir "${SCAR_CASCADE_MODEL}/fold_${FOLDS}/validation" \
  --scar-labels-dir "${SCAR_CASCADE_RAW}/labelsTr" \
  --edema-old-dir "${EDEMA_OLD_MODEL}/fold_${FOLDS}/validation" \
  --edema-cascade-dir "${EDEMA_CASCADE_MODEL}/fold_${FOLDS}/validation" \
  --edema-labels-dir "${EDEMA_CASCADE_RAW}/labelsTr" \
  --report "${CASCADE_DIR}/validation_weight_report.json" \
  --env-output "${SELECTED_WEIGHTS_ENV}"
