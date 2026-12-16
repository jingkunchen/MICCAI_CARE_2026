#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/scripts/00_check_environment.sh"
CLEAN="${CLEAN:-1}" "${SCRIPT_DIR}/scripts/01_build_prior_datasets.sh"
"${SCRIPT_DIR}/scripts/02_preprocess_prior_datasets.sh"
"${SCRIPT_DIR}/scripts/03_train_prior_models.sh"
"${SCRIPT_DIR}/scripts/04_predict_prior_for_cascade_sources.sh"
CLEAN="${CLEAN:-1}" "${SCRIPT_DIR}/scripts/05_build_cascade_datasets.sh"
"${SCRIPT_DIR}/scripts/06_preprocess_cascade_datasets.sh"
"${SCRIPT_DIR}/scripts/07_train_cascade_lesions.sh"
"${SCRIPT_DIR}/scripts/08_validate_select_weights.sh"
"${SCRIPT_DIR}/scripts/09_predict_and_package.sh"
