#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

DATASET_ID="${DATASET_ID:-401}"
DATASET_NAME="${DATASET_NAME:-Dataset401_CARE2026_WholeHeart_CT}"
CONFIGURATION="${CONFIGURATION:-3d_fullres}"
FOLDS="${FOLDS:-0 1 2 3 4}"
GPU="${GPU:-0}"
RUN_NAME="${RUN_NAME:-ct_reliability_oof_recovered}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${TRACK4_ROOT}/outputs/${RUN_NAME}}"
PYTHON="${PYTHON:-python}"
OVERWRITE="${OVERWRITE:-0}"
DISABLE_TTA="${DISABLE_TTA:-0}"

STU_TRAINER="${STU_TRAINER:-STUNetTrainer_base_ft_1000epochs}"
STU_NNUNET_RESULTS="${STU_NNUNET_RESULTS:-${TRACK4_DATASET_ROOT}/nnUNet_result_stunet}"
STU_NNUNET_PREPROCESSED="${STU_NNUNET_PREPROCESSED:-${TRACK4_DATASET_ROOT}/nnUNet_preprocessed_stunet}"
BASE_TRAINER="${BASE_TRAINER:-nnUNetTrainer}"
BASE_NNUNET_RESULTS="${BASE_NNUNET_RESULTS:-${TRACK4_DATASET_ROOT}/nnUNet_result}"
BASE_NNUNET_PREPROCESSED="${BASE_NNUNET_PREPROCESSED:-${TRACK4_DATASET_ROOT}/nnUNet_preprocessed}"

IMAGES_TR="${nnUNet_raw}/${DATASET_NAME}/imagesTr"
LABELS_TR="${nnUNet_raw}/${DATASET_NAME}/labelsTr"
METRICS_DIR="${OUTPUT_ROOT}/metrics"

if [[ "${OVERWRITE}" == "1" ]]; then
  rm -rf "${OUTPUT_ROOT}"
fi
mkdir -p "${OUTPUT_ROOT}" "${METRICS_DIR}"

make_split_inputs() {
  local fold="$1"
  local out_dir="$2"
  "${PYTHON}" - "$IMAGES_TR" "$out_dir" "$fold" <<'PY'
from pathlib import Path
import shutil
import sys

from sklearn.model_selection import KFold

images_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
fold = int(sys.argv[3])
cases = sorted(p.name[:-12] for p in images_dir.glob("*_0000.nii.gz"))
split = list(KFold(n_splits=5, shuffle=True, random_state=12345).split(cases))[fold][1]
out_dir.mkdir(parents=True, exist_ok=True)
for item in out_dir.glob("*.nii.gz"):
    item.unlink()
for idx in split:
    case = cases[idx]
    shutil.copy2(images_dir / f"{case}_0000.nii.gz", out_dir / f"{case}_0000.nii.gz")
print(f"fold_{fold}: {len(split)} cases")
PY
}

predict_model_fold() {
  local fold="$1"
  local input_dir="$2"
  local output_dir="$3"
  local trainer="$4"
  local results_root="$5"
  local preprocessed_root="$6"
  local tta_args=()
  if [[ "${DISABLE_TTA}" == "1" ]]; then
    tta_args+=(--disable_tta)
  fi

  mkdir -p "${output_dir}"
  (
    export nnUNet_results="${results_root}"
    export nnUNet_preprocessed="${preprocessed_root}"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPU}" nnUNetv2_predict \
      -i "${input_dir}" \
      -o "${output_dir}" \
      -d "${DATASET_ID}" \
      -c "${CONFIGURATION}" \
      -tr "${trainer}" \
      -f "${fold}" \
      -chk checkpoint_final.pth \
      -npp 1 -nps 1 \
      "${tta_args[@]}"
  )
}

for fold in ${FOLDS}; do
  fold_input="${OUTPUT_ROOT}/fold_${fold}/images"
  make_split_inputs "${fold}" "${fold_input}"

  stu_raw="${OUTPUT_ROOT}/stu_raw/fold_${fold}/validation"
  stu_legacy="${OUTPUT_ROOT}/stu_legacy/fold_${fold}/validation"
  base_raw="${OUTPUT_ROOT}/baseline_raw/fold_${fold}/validation"
  base_legacy="${OUTPUT_ROOT}/baseline_legacy/fold_${fold}/validation"
  final_fused="${OUTPUT_ROOT}/final_pipeline/fold_${fold}/validation_prelegacy"
  final_legacy="${OUTPUT_ROOT}/final_pipeline/fold_${fold}/validation"

  predict_model_fold "${fold}" "${fold_input}" "${stu_raw}" "${STU_TRAINER}" "${STU_NNUNET_RESULTS}" "${STU_NNUNET_PREPROCESSED}"
  "${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
    --input-dir "${stu_raw}" \
    --output-dir "${stu_legacy}" \
    --label-space train \
    --preset legacy

  predict_model_fold "${fold}" "${fold_input}" "${base_raw}" "${BASE_TRAINER}" "${BASE_NNUNET_RESULTS}" "${BASE_NNUNET_PREPROCESSED}"
  "${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
    --input-dir "${base_raw}" \
    --output-dir "${base_legacy}" \
    --label-space train \
    --preset legacy

  "${PYTHON}" "${TRACK4_ROOT}/scripts/fuse_selected_labels.py" \
    --base-dir "${stu_legacy}" \
    --donor-dir "${base_legacy}" \
    --output-dir "${final_fused}" \
    --selected-labels 4 \
    --protect-labels 1,2,3,5,6,7 \
    --mode add-only \
    --overwrite

  "${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
    --input-dir "${final_fused}" \
    --output-dir "${final_legacy}" \
    --label-space train \
    --preset legacy
done

"${PYTHON}" "${TRACK4_ROOT}/scripts/evaluate_segmentation_metrics.py" \
  --run "baseline_legacy=${OUTPUT_ROOT}/baseline_legacy" \
  --run "stu_legacy=${OUTPUT_ROOT}/stu_legacy" \
  --run "final_pipeline=${OUTPUT_ROOT}/final_pipeline" \
  --folds ${FOLDS} \
  --gt-dir "${LABELS_TR}" \
  --label-space train \
  --case-csv "${METRICS_DIR}/${RUN_NAME}_case_metrics.csv" \
  --summary-csv "${METRICS_DIR}/${RUN_NAME}_summary.csv" \
  --summary-md "${METRICS_DIR}/${RUN_NAME}_summary.md"

"${PYTHON}" "${TRACK4_ROOT}/scripts/analyze_ct_reliability_for_paper.py" \
  --case-csv "baseline_legacy=${METRICS_DIR}/${RUN_NAME}_case_metrics.csv" \
  --case-csv "stu_legacy=${METRICS_DIR}/${RUN_NAME}_case_metrics.csv" \
  --case-csv "final_pipeline=${METRICS_DIR}/${RUN_NAME}_case_metrics.csv" \
  --primary-run stu_legacy \
  --donor-run baseline_legacy \
  --final-run final_pipeline \
  --gt-dir "${LABELS_TR}" \
  --pred-dir "stu_legacy=${OUTPUT_ROOT}/stu_legacy" \
  --pred-dir "baseline_legacy=${OUTPUT_ROOT}/baseline_legacy" \
  --pred-dir "final_pipeline=${OUTPUT_ROOT}/final_pipeline" \
  --output-dir "${METRICS_DIR}/paper_analysis"

echo "OOF metrics: ${METRICS_DIR}/${RUN_NAME}_summary.md"
echo "Paper analysis: ${METRICS_DIR}/paper_analysis"
