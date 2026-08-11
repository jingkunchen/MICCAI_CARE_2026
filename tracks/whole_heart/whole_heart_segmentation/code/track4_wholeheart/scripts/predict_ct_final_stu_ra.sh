#!/usr/bin/env bash
set -euo pipefail

show_help() {
  cat <<'EOF'
Usage:
  bash track4_wholeheart/scripts/predict_ct_final_stu_ra.sh

Submission-oriented CT final pipeline:
  STU-Net1000 5-fold prediction
    -> CT legacy postprocess
    -> baseline CT 5-fold donor prediction
    -> baseline CT legacy postprocess
    -> RA add-only import from baseline donor into STU result
    -> CT legacy postprocess again
    -> restore official CARE label values
    -> optional sanity check

Common environment overrides:
  RUN_NAME=ct_final_stu1000_blra
  INPUT_DIR=<imagesTs dir>
  MAPPING_JSON=<conversion_mapping.json>
  FOLDS="0 1 2 3 4"
  GPU=0
  SANITY_CHECK=1
  STU_NNUNET_ROOT=/path/to/STU-Net/nnUNet-2.2
  STU_NNUNET_RESULTS=<nnUNet_result_stunet>
  STU_NNUNET_PREPROCESSED=<nnUNet_preprocessed_stunet>
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  show_help
  exit 0
fi

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

DATASET_ID="${DATASET_ID:-401}"
DATASET_NAME="${DATASET_NAME:-Dataset401_CARE2026_WholeHeart_CT}"
CONFIGURATION="${CONFIGURATION:-3d_fullres}"
FOLDS="${FOLDS:-0 1 2 3 4}"
GPU="${GPU:-0}"
RUN_NAME="${RUN_NAME:-ct_final_stu1000_blra}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${TRACK4_ROOT}/outputs/${RUN_NAME}}"
INPUT_DIR="${INPUT_DIR:-${nnUNet_raw}/${DATASET_NAME}/imagesTs}"
MAPPING_JSON="${MAPPING_JSON:-${nnUNet_raw}/${DATASET_NAME}/conversion_mapping.json}"
SANITY_CHECK="${SANITY_CHECK:-0}"
OVERWRITE="${OVERWRITE:-1}"
PYTHON="${PYTHON:-python}"

STU_TRAINER="${STU_TRAINER:-STUNetTrainer_base_ft_1000epochs}"
STU_CHECKPOINT="${STU_CHECKPOINT:-checkpoint_final.pth}"
STU_NNUNET_ROOT="${STU_NNUNET_ROOT:-${TRACK4_ROOT}/../external/STU-Net/nnUNet-2.2}"
STU_NNUNET_RESULTS="${STU_NNUNET_RESULTS:-${TRACK4_DATASET_ROOT}/nnUNet_result_stunet}"
STU_NNUNET_PREPROCESSED="${STU_NNUNET_PREPROCESSED:-${TRACK4_DATASET_ROOT}/nnUNet_preprocessed_stunet}"

BASE_TRAINER="${BASE_TRAINER:-nnUNetTrainer}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-checkpoint_final.pth}"
BASE_NNUNET_RESULTS="${BASE_NNUNET_RESULTS:-${TRACK4_DATASET_ROOT}/nnUNet_result}"
BASE_NNUNET_PREPROCESSED="${BASE_NNUNET_PREPROCESSED:-${TRACK4_DATASET_ROOT}/nnUNet_preprocessed}"

STU_RAW_DIR="${STU_RAW_DIR:-${OUTPUT_ROOT}/stu_raw}"
STU_LEGACY_DIR="${STU_LEGACY_DIR:-${OUTPUT_ROOT}/stu_legacy}"
BASE_RAW_DIR="${BASE_RAW_DIR:-${OUTPUT_ROOT}/baseline_raw}"
BASE_LEGACY_DIR="${BASE_LEGACY_DIR:-${OUTPUT_ROOT}/baseline_legacy}"
RA_FUSED_DIR="${RA_FUSED_DIR:-${OUTPUT_ROOT}/stu_legacy_blra_addonly}"
FINAL_TRAIN_LABEL_DIR="${FINAL_TRAIN_LABEL_DIR:-${OUTPUT_ROOT}/stu_legacy_blra_addonly_relegacy}"
OFFICIAL_DIR="${OFFICIAL_DIR:-${OUTPUT_ROOT}/official_labels}"

require_dir() {
  local path="$1"
  if [[ ! -d "${path}" ]]; then
    echo "ERROR: missing directory: ${path}" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: missing file: ${path}" >&2
    exit 1
  fi
}

require_dir "${INPUT_DIR}"
require_file "${MAPPING_JSON}"
require_dir "${STU_NNUNET_RESULTS}"
require_dir "${BASE_NNUNET_RESULTS}"
if [[ ! -d "${STU_NNUNET_ROOT}" ]]; then
  echo "ERROR: missing STU_NNUNET_ROOT: ${STU_NNUNET_ROOT}" >&2
  exit 1
fi

if [[ "${OVERWRITE}" == "1" ]]; then
  rm -rf "${OUTPUT_ROOT}"
fi
mkdir -p "${OUTPUT_ROOT}"

cat <<EOF
CT final STU + baseline RA pipeline
output_root=${OUTPUT_ROOT}
input_dir=${INPUT_DIR}
mapping_json=${MAPPING_JSON}
folds=${FOLDS}
gpu=${GPU}
stu_trainer=${STU_TRAINER}
stu_results=${STU_NNUNET_RESULTS}
baseline_trainer=${BASE_TRAINER}
baseline_results=${BASE_NNUNET_RESULTS}
tta=enabled
sanity_check=${SANITY_CHECK}
EOF

(
  export nnUNet_results="${STU_NNUNET_RESULTS}"
  export nnUNet_preprocessed="${STU_NNUNET_PREPROCESSED}"
  export PYTHONPATH="${STU_NNUNET_ROOT}:${PYTHONPATH:-}"
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
  mkdir -p "${STU_RAW_DIR}"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="${GPU}" nnUNetv2_predict \
    -i "${INPUT_DIR}" \
    -o "${STU_RAW_DIR}" \
    -d "${DATASET_ID}" \
    -tr "${STU_TRAINER}" \
    -p nnUNetPlans \
    -c "${CONFIGURATION}" \
    -f ${FOLDS} \
    -chk "${STU_CHECKPOINT}" \
    -npp 1 -nps 1
)

"${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
  --input-dir "${STU_RAW_DIR}" \
  --output-dir "${STU_LEGACY_DIR}" \
  --label-space train \
  --preset legacy

(
  export nnUNet_results="${BASE_NNUNET_RESULTS}"
  export nnUNet_preprocessed="${BASE_NNUNET_PREPROCESSED}"
  mkdir -p "${BASE_RAW_DIR}"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="${GPU}" nnUNetv2_predict \
    -i "${INPUT_DIR}" \
    -o "${BASE_RAW_DIR}" \
    -d "${DATASET_ID}" \
    -c "${CONFIGURATION}" \
    -tr "${BASE_TRAINER}" \
    -f ${FOLDS} \
    -chk "${BASE_CHECKPOINT}" \
    -npp 1 -nps 1
)

"${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
  --input-dir "${BASE_RAW_DIR}" \
  --output-dir "${BASE_LEGACY_DIR}" \
  --label-space train \
  --preset legacy

"${PYTHON}" "${TRACK4_ROOT}/scripts/fuse_selected_labels.py" \
  --base-dir "${STU_LEGACY_DIR}" \
  --donor-dir "${BASE_LEGACY_DIR}" \
  --output-dir "${RA_FUSED_DIR}" \
  --selected-labels 4 \
  --protect-labels 1,2,3,5,6,7 \
  --mode add-only \
  --overwrite

"${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
  --input-dir "${RA_FUSED_DIR}" \
  --output-dir "${FINAL_TRAIN_LABEL_DIR}" \
  --label-space train \
  --preset legacy

"${PYTHON}" "${TRACK4_ROOT}/scripts/restore_label_values.py" \
  --pred-dir "${FINAL_TRAIN_LABEL_DIR}" \
  --mapping-json "${MAPPING_JSON}" \
  --output-dir "${OFFICIAL_DIR}"

if [[ "${SANITY_CHECK}" == "1" ]]; then
  "${PYTHON}" "${TRACK4_ROOT}/scripts/check_prediction_sanity.py" \
    --input-dir "${INPUT_DIR}" \
    --pred-dir "${OFFICIAL_DIR}" \
    --mapping-json "${MAPPING_JSON}" \
    --label-space official
fi

echo "Done."
echo "Final train-label predictions: ${FINAL_TRAIN_LABEL_DIR}"
echo "Official-label predictions: ${OFFICIAL_DIR}"
