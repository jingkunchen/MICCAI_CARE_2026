#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

nnUNetv2_plan_and_preprocess -d "${SCAR_PRIOR_ID}" -c "${CONFIGURATION}" --verify_dataset_integrity -np "${NUM_PROCESSES}"
nnUNetv2_plan_and_preprocess -d "${EDEMA_PRIOR_ID}" -c "${CONFIGURATION}" --verify_dataset_integrity -np "${NUM_PROCESSES}"
