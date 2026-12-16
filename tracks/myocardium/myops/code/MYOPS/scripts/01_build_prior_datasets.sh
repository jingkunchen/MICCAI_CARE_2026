#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

clean_args=()
if [ "${CLEAN:-0}" = "1" ]; then
  clean_args+=(--clean)
fi

python "${CASCADE_DIR}/python/prepare_prior_datasets.py" \
  --train-root "${TRAIN_ROOT}" \
  --output-dir "${SCAR_PRIOR_RAW}" \
  --dataset-id "${SCAR_PRIOR_ID}" \
  --dataset-name "${SCAR_PRIOR_NAME}" \
  --task scar \
  "${clean_args[@]}"

python "${CASCADE_DIR}/python/prepare_prior_datasets.py" \
  --train-root "${TRAIN_ROOT}" \
  --output-dir "${EDEMA_PRIOR_RAW}" \
  --dataset-id "${EDEMA_PRIOR_ID}" \
  --dataset-name "${EDEMA_PRIOR_NAME}" \
  --task edema \
  "${clean_args[@]}"
