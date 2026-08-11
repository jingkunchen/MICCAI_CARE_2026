#!/usr/bin/env bash
set -euo pipefail

show_help() {
  cat <<'EOF'
Usage:
  BASE_TRAIN_LABEL_ROOT=/path/to/tuned_roi_oof/train_labels \
  REFERENCE_FINAL_ROOT=/path/to/current_v3_oof/fused_classaware \
  bash track4_wholeheart/scripts/run_mr_sictta_lite_fusion_oof.sh

Runs an MR-only SicTTA-lite supplemental OOF experiment:
  MAE ResEncL donor with SicTTA-lite TTA
    -> class-aware-hd postprocess
    -> add-only import LV/RV/Myo/PA into tuned AO/Myo ROI base
    -> protect LA/RA/AO
    -> class-aware-hd postprocess
    -> DSC/HD/ASSD comparison by class/fold/center

Common environment overrides:
  FOLDS="0 1 2 3 4"
  GPU=0
  RUN_NAME=mr_sictta_lite_fusion_oof
  BASE_TRAIN_LABEL_ROOT=<required tuned ROI OOF root>
  REFERENCE_FINAL_ROOT=<optional current final OOF root>
  MAX_CASES_PER_CENTER=1        smoke-test one C/D and one E case per fold
  MAX_CASES=                    optional total case cap per fold
  SIC_STEPS=1
  SIC_LR=5e-6
  SIC_ADAPTATION_MODE=episodic  episodic|continual
  SIC_QUALITY_GATE=ccd          ccd|off
  DISABLE_MIRRORING=0

The script never modifies the submission Docker or current final outputs.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  show_help
  exit 0
fi

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

DATASET_ID="${DATASET_ID:-402}"
DATASET_NAME="${DATASET_NAME:-Dataset402_CARE2026_WholeHeart_MR}"
CONFIGURATION="${CONFIGURATION:-3d_fullres}"
FOLDS="${FOLDS:-0 1 2 3 4}"
GPU="${GPU:-0}"
RUN_NAME="${RUN_NAME:-mr_sictta_lite_fusion_oof}"
OUT_ROOT="${OUT_ROOT:-${TRACK4_ROOT}/outputs/internal_val_${RUN_NAME}}"
OVERWRITE="${OVERWRITE:-1}"
PYTHON="${PYTHON:-python}"

INPUT_DIR="${INPUT_DIR:-${nnUNet_raw}/${DATASET_NAME}/imagesTr}"
SPLITS_JSON="${SPLITS_JSON:-${nnUNet_preprocessed}/${DATASET_NAME}/splits_final.json}"
GT_DIR="${GT_DIR:-${nnUNet_preprocessed}/${DATASET_NAME}/gt_segmentations}"
METRICS_DIR="${METRICS_DIR:-${TRACK4_ROOT}/outputs/metrics}"
LOG_DIR="${LOG_DIR:-${TRACK4_ROOT}/outputs/logs}"

BASE_TRAIN_LABEL_ROOT="${BASE_TRAIN_LABEL_ROOT:?Set BASE_TRAIN_LABEL_ROOT to tuned AO/Myo ROI OOF train-label predictions.}"
REFERENCE_FINAL_ROOT="${REFERENCE_FINAL_ROOT:-}"
REFERENCE_RUN_NAME="${REFERENCE_RUN_NAME:-current_final}"

MAE_CHECKPOINT_NAME="${MAE_CHECKPOINT_NAME:-checkpoint_final.pth}"
TILE_STEP_SIZE="${TILE_STEP_SIZE:-0.5}"
DISABLE_MIRRORING="${DISABLE_MIRRORING:-0}"
MAX_CASES="${MAX_CASES:-}"
MAX_CASES_PER_CENTER="${MAX_CASES_PER_CENTER:-}"
SAVE_PROBABILITIES="${SAVE_PROBABILITIES:-0}"

SIC_STEPS="${SIC_STEPS:-1}"
SIC_LR="${SIC_LR:-5e-6}"
SIC_PARAM_SCOPE="${SIC_PARAM_SCOPE:-norm-affine}"
SIC_ADAPTATION_MODE="${SIC_ADAPTATION_MODE:-episodic}"
SIC_ENTROPY_WEIGHT="${SIC_ENTROPY_WEIGHT:-1.0}"
SIC_STRONG_CONSISTENCY_WEIGHT="${SIC_STRONG_CONSISTENCY_WEIGHT:-0.5}"
SIC_ANCHOR_CONSISTENCY_WEIGHT="${SIC_ANCHOR_CONSISTENCY_WEIGHT:-0.25}"
SIC_CONFIDENCE_THRESHOLD="${SIC_CONFIDENCE_THRESHOLD:-0.55}"
SIC_ENTROPY_PERCENTILE="${SIC_ENTROPY_PERCENTILE:-40}"
SIC_NOISE_STD="${SIC_NOISE_STD:-0.01}"
SIC_BRIGHTNESS_STD="${SIC_BRIGHTNESS_STD:-0.02}"
SIC_MAX_GRAD_NORM="${SIC_MAX_GRAD_NORM:-1.0}"
SIC_QUALITY_GATE="${SIC_QUALITY_GATE:-ccd}"
SIC_QUALITY_MIN_HISTORY="${SIC_QUALITY_MIN_HISTORY:-3}"
SIC_QUALITY_MAX_HISTORY="${SIC_QUALITY_MAX_HISTORY:-40}"
SIC_QUALITY_QUANTILE="${SIC_QUALITY_QUANTILE:-0.6}"
SIC_QUALITY_SLACK="${SIC_QUALITY_SLACK:-0.05}"
SIC_QUALITY_SAMPLE_POINTS="${SIC_QUALITY_SAMPLE_POINTS:-4096}"
SIC_QUALITY_FOREGROUND_THRESHOLD="${SIC_QUALITY_FOREGROUND_THRESHOLD:-0.1}"
SIC_QUALITY_INCLUDE_BACKGROUND="${SIC_QUALITY_INCLUDE_BACKGROUND:-0}"

safe_clean_dir() {
  local target="$1"
  if [[ "${OVERWRITE}" != "1" || -z "${target}" ]]; then
    return 0
  fi
  case "${target}" in
    "${TRACK4_ROOT}/outputs/"*)
      rm -rf "${target}"
      ;;
    *)
      echo "ERROR: refusing to remove non-output directory: ${target}" >&2
      exit 1
      ;;
  esac
}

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

read -r -a FOLD_ARRAY <<< "${FOLDS}"
EXTRA_CASE_ARGS=()
if [[ -n "${MAX_CASES}" ]]; then
  EXTRA_CASE_ARGS+=(--max-cases "${MAX_CASES}")
fi
if [[ -n "${MAX_CASES_PER_CENTER}" ]]; then
  EXTRA_CASE_ARGS+=(--max-cases-per-center "${MAX_CASES_PER_CENTER}")
fi
if [[ "${SAVE_PROBABILITIES}" == "1" ]]; then
  EXTRA_CASE_ARGS+=(--save-probabilities)
fi
if [[ "${DISABLE_MIRRORING}" == "1" ]]; then
  EXTRA_CASE_ARGS+=(--disable-mirroring)
fi
if [[ "${SIC_QUALITY_INCLUDE_BACKGROUND}" == "1" ]]; then
  EXTRA_CASE_ARGS+=(--quality-include-background)
fi

require_dir "${INPUT_DIR}"
require_file "${SPLITS_JSON}"
require_dir "${GT_DIR}"
require_dir "${BASE_TRAIN_LABEL_ROOT}"
if [[ -n "${REFERENCE_FINAL_ROOT}" ]]; then
  require_dir "${REFERENCE_FINAL_ROOT}"
fi

safe_clean_dir "${OUT_ROOT}"
mkdir -p "${OUT_ROOT}" "${METRICS_DIR}" "${LOG_DIR}"

cat <<EOF
MR SicTTA-lite fusion OOF experiment
track4_root=${TRACK4_ROOT}
dataset=${DATASET_ID} ${DATASET_NAME}
input_dir=${INPUT_DIR}
splits_json=${SPLITS_JSON}
gt_dir=${GT_DIR}
folds=${FOLDS}
gpu=${GPU}
out_root=${OUT_ROOT}
base_train_label_root=${BASE_TRAIN_LABEL_ROOT}
reference_final_root=${REFERENCE_FINAL_ROOT:-<none>}
tta=$([[ "${DISABLE_MIRRORING}" == "1" ]] && echo disabled || echo enabled)
sic_steps=${SIC_STEPS}
sic_lr=${SIC_LR}
sic_param_scope=${SIC_PARAM_SCOPE}
sic_adaptation_mode=${SIC_ADAPTATION_MODE}
sic_quality_gate=${SIC_QUALITY_GATE}
max_cases=${MAX_CASES:-<none>}
max_cases_per_center=${MAX_CASES_PER_CENTER:-<none>}
EOF

run_sictta_predict() {
  local fold="$1"
  local output_dir="$2"
  local log_file="${LOG_DIR}/${RUN_NAME}_sictta_fold${fold}.log"

  safe_clean_dir "${output_dir}"
  mkdir -p "${output_dir}"
  {
    echo "[start] $(date -Iseconds)"
    echo "fold=${fold}"
    source "${TRACK4_ROOT}/scripts/env_mae.sh"
    MAE_MODEL_DIR="${MAE_MODEL_DIR:-${nnUNet_results}/${DATASET_NAME}/PretrainedTrainer__ptPlans__ResEncL_OpenMind_MAE____Spacing__1.00_0.89_0.89___Norm__Z__3d_fullres}"
    require_dir "${MAE_MODEL_DIR}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${MAE_BIN_DIR}/python" "${TRACK4_ROOT}/scripts/predict_sictta_lite.py" \
      --model-dir "${MAE_MODEL_DIR}" \
      --input-dir "${INPUT_DIR}" \
      --output-dir "${output_dir}" \
      --folds "${fold}" \
      --checkpoint "${MAE_CHECKPOINT_NAME}" \
      --splits-json "${SPLITS_JSON}" \
      --use-split-val \
      --device cuda \
      --tile-step-size "${TILE_STEP_SIZE}" \
      --overwrite \
      --steps "${SIC_STEPS}" \
      --lr "${SIC_LR}" \
      --param-scope "${SIC_PARAM_SCOPE}" \
      --adaptation-mode "${SIC_ADAPTATION_MODE}" \
      --entropy-weight "${SIC_ENTROPY_WEIGHT}" \
      --strong-consistency-weight "${SIC_STRONG_CONSISTENCY_WEIGHT}" \
      --anchor-consistency-weight "${SIC_ANCHOR_CONSISTENCY_WEIGHT}" \
      --confidence-threshold "${SIC_CONFIDENCE_THRESHOLD}" \
      --entropy-percentile "${SIC_ENTROPY_PERCENTILE}" \
      --noise-std "${SIC_NOISE_STD}" \
      --brightness-std "${SIC_BRIGHTNESS_STD}" \
      --max-grad-norm "${SIC_MAX_GRAD_NORM}" \
      --quality-gate "${SIC_QUALITY_GATE}" \
      --quality-min-history "${SIC_QUALITY_MIN_HISTORY}" \
      --quality-max-history "${SIC_QUALITY_MAX_HISTORY}" \
      --quality-quantile "${SIC_QUALITY_QUANTILE}" \
      --quality-slack "${SIC_QUALITY_SLACK}" \
      --quality-sample-points "${SIC_QUALITY_SAMPLE_POINTS}" \
      --quality-foreground-threshold "${SIC_QUALITY_FOREGROUND_THRESHOLD}" \
      "${EXTRA_CASE_ARGS[@]}"
    echo "[done] $(date -Iseconds)"
  } 2>&1 | tee "${log_file}"
}

postprocess_dir() {
  local input_dir="$1"
  local output_dir="$2"

  safe_clean_dir "${output_dir}"
  mkdir -p "${output_dir}"
  "${PYTHON}" "${TRACK4_ROOT}/scripts/postprocess_predictions.py" \
    --input-dir "${input_dir}" \
    --output-dir "${output_dir}" \
    --label-space train \
    --preset class-aware-hd
}

copy_matching_predictions() {
  local source_dir="$1"
  local reference_dir="$2"
  local output_dir="$3"

  require_dir "${source_dir}"
  require_dir "${reference_dir}"
  safe_clean_dir "${output_dir}"
  mkdir -p "${output_dir}"

  local copied=0
  local reference_path
  local source_path
  for reference_path in "${reference_dir}"/*.nii.gz; do
    if [[ ! -e "${reference_path}" ]]; then
      continue
    fi
    source_path="${source_dir}/$(basename "${reference_path}")"
    if [[ ! -f "${source_path}" ]]; then
      echo "ERROR: missing source prediction matching $(basename "${reference_path}"): ${source_path}" >&2
      exit 1
    fi
    cp -a "${source_path}" "${output_dir}/"
    copied=$((copied + 1))
  done
  echo "Copied ${copied} matching predictions from ${source_dir} to ${output_dir}"
}

SIC_RAW_ROOT="${OUT_ROOT}/mae_sictta_raw"
SIC_POST_ROOT="${OUT_ROOT}/mae_sictta_classaware"
FUSION_ROOT="${OUT_ROOT}/roi_mae_sictta_fusion"

for fold in "${FOLD_ARRAY[@]}"; do
  echo "=== fold ${fold}: MAE donor + SicTTA-lite ==="
  run_sictta_predict "${fold}" "${SIC_RAW_ROOT}/fold_${fold}/validation"
  echo "=== fold ${fold}: class-aware-hd donor postprocess ==="
  postprocess_dir "${SIC_RAW_ROOT}/fold_${fold}/validation" "${SIC_POST_ROOT}/fold_${fold}/validation"
done

FUSION_BASE_ROOT="${BASE_TRAIN_LABEL_ROOT}"
REFERENCE_FOR_EVAL_ROOT="${REFERENCE_FINAL_ROOT}"
if [[ -n "${MAX_CASES}" || -n "${MAX_CASES_PER_CENTER}" ]]; then
  FUSION_BASE_ROOT="${OUT_ROOT}/base_subset_for_fusion"
  for fold in "${FOLD_ARRAY[@]}"; do
    copy_matching_predictions \
      "${BASE_TRAIN_LABEL_ROOT}/fold_${fold}/validation" \
      "${SIC_POST_ROOT}/fold_${fold}/validation" \
      "${FUSION_BASE_ROOT}/fold_${fold}/validation"
  done

  if [[ -n "${REFERENCE_FINAL_ROOT}" ]]; then
    REFERENCE_FOR_EVAL_ROOT="${OUT_ROOT}/reference_subset_for_eval"
    for fold in "${FOLD_ARRAY[@]}"; do
      copy_matching_predictions \
        "${REFERENCE_FINAL_ROOT}/fold_${fold}/validation" \
        "${SIC_POST_ROOT}/fold_${fold}/validation" \
        "${REFERENCE_FOR_EVAL_ROOT}/fold_${fold}/validation"
    done
  fi
fi

BASE_ROOT="${FUSION_BASE_ROOT}" \
DONOR_ROOT="${SIC_POST_ROOT}" \
OUTPUT_ROOT="${FUSION_ROOT}" \
PYTHON="${PYTHON}" \
POSTPROCESS=1 \
POSTPROCESS_PRESET=class-aware-hd \
OVERWRITE=1 \
  bash "${TRACK4_ROOT}/scripts/fuse_mr_roi_mae_labels.sh"

CASE_CSV="${METRICS_DIR}/${RUN_NAME}_case_dsc_hd_assd.csv"
SUMMARY_CSV="${METRICS_DIR}/${RUN_NAME}_summary.csv"
SUMMARY_MD="${METRICS_DIR}/${RUN_NAME}_summary.md"
COMPARE_CSV="${METRICS_DIR}/${RUN_NAME}_vs_reference.csv"
COMPARE_MD="${METRICS_DIR}/${RUN_NAME}_vs_reference.md"
CENTER_CSV="${METRICS_DIR}/${RUN_NAME}_center_summary.csv"
CENTER_MD="${METRICS_DIR}/${RUN_NAME}_center_summary.md"

RUN_ARGS=()
if [[ -n "${REFERENCE_FOR_EVAL_ROOT}" ]]; then
  RUN_ARGS+=(--run "${REFERENCE_RUN_NAME}=${REFERENCE_FOR_EVAL_ROOT}")
fi
RUN_ARGS+=(--run "tuned_roi_base=${FUSION_BASE_ROOT}")
RUN_ARGS+=(--run "sictta_lite_fusion=${FUSION_ROOT}/fused_classaware")

"${PYTHON}" "${TRACK4_ROOT}/scripts/evaluate_segmentation_metrics.py" \
  "${RUN_ARGS[@]}" \
  --folds "${FOLD_ARRAY[@]}" \
  --gt-dir "${GT_DIR}" \
  --label-space train \
  --case-csv "${CASE_CSV}" \
  --summary-csv "${SUMMARY_CSV}" \
  --summary-md "${SUMMARY_MD}"

BASELINE_FOR_COMPARE="${REFERENCE_RUN_NAME}"
if [[ -z "${REFERENCE_FINAL_ROOT}" ]]; then
  BASELINE_FOR_COMPARE="tuned_roi_base"
fi

"${PYTHON}" "${TRACK4_ROOT}/scripts/compare_metric_summaries.py" \
  --summary-csv "${SUMMARY_CSV}" \
  --baseline-run "${BASELINE_FOR_COMPARE}" \
  --output-csv "${COMPARE_CSV}" \
  --output-md "${COMPARE_MD}" \
  --include-folds

"${PYTHON}" "${TRACK4_ROOT}/scripts/summarize_metrics_by_center.py" \
  --case-csv "${CASE_CSV}" \
  --output-csv "${CENTER_CSV}" \
  --output-md "${CENTER_MD}"

echo "Done."
echo "SicTTA donor postprocessed: ${SIC_POST_ROOT}"
echo "Fused predictions: ${FUSION_ROOT}/fused_classaware"
echo "Summary: ${SUMMARY_MD}"
echo "Reference comparison: ${COMPARE_MD}"
echo "Center summary: ${CENTER_MD}"
