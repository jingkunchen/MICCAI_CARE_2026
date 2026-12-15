#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${INPUT_DIR:-/input}"
OUTPUT_DIR="${OUTPUT_DIR:-/output}"
WORK_DIR="${WORK_DIR:-/output/_care26_work}"
APP_ROOT="/workspace/app"
DATASET_ID="${DATASET_ID:-126}"
DATASET_NAME="Dataset${DATASET_ID}_CARE26_LIVER"
TRAINER="${TRAINER:-nnUNetTrainer}"
FOLDS="${FOLDS:-all}"
LOWRES_CONFIG="${LOWRES_CONFIG:-3d_lowres}"
CASCADE_CONFIG="${CASCADE_CONFIG:-3d_cascade_fullres}"
LOWRES_CHECKPOINT="${LOWRES_CHECKPOINT:-checkpoint_final.pth}"
CASCADE_CHECKPOINT="${CASCADE_CHECKPOINT:-checkpoint_final.pth}"
CONNECTIVITY="${CONNECTIVITY:-26}"
CARE26_ID_TTA_MODE="${CARE26_ID_TTA_MODE:-off}"
CARE26_OOD_TTA_MODE="${CARE26_OOD_TTA_MODE:-sictta_all}"
CARE26_SICTTA_LR="${CARE26_SICTTA_LR:-1e-5}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CARE26_SICTTA_LR
export CARE26_CODE_ROOT="$APP_ROOT"

mkdir -p "$OUTPUT_DIR/LiSeg_pred" "$WORK_DIR/tmp"
rm -rf "$OUTPUT_DIR/LiSeg_pred"/* "$WORK_DIR/id" "$WORK_DIR/ood" "$WORK_DIR/input_id" "$WORK_DIR/input_ood"

python /workspace/app/split_input_by_domain.py \
  --input-dir "$INPUT_DIR" \
  --id-dir "$WORK_DIR/input_id" \
  --ood-dir "$WORK_DIR/input_ood"

run_domain() {
  local domain="$1"
  local split_input="$2"
  local domain_work="$3"
  local model_root="$4"
  local tta_mode="$5"
  local count_file="$split_input/.case_count"
  local case_count="0"
  if [[ -f "$count_file" ]]; then
    case_count="$(cat "$count_file")"
  fi
  if [[ "$case_count" == "0" ]]; then
    printf '[entrypoint] skip %s domain: no cases\n' "$domain"
    return 0
  fi

  export nnUNet_raw="$domain_work/nnUNet_raw"
  export nnUNet_preprocessed="$domain_work/nnUNet_preprocessed"
  export nnUNet_results="$model_root/nnUNet_result"
  export TMPDIR="$domain_work/tmp"
  export TEMP="$domain_work/tmp"
  export TMP="$domain_work/tmp"
  export CARE26_PRED_MAPPING_JSON="$nnUNet_raw/$DATASET_NAME/care26_test_name_mapping.json"
  export CARE26_TTA_MODE="$tta_mode"
  export CARE26_INFER_LOG="$domain_work/log_infer_cascade_test.txt"

  local images_ts="$nnUNet_raw/$DATASET_NAME/imagesTs"
  local lowres_pred_dir="$domain_work/predictions/$DATASET_NAME/imagesTs_cascade_lowres_test"
  local pred_dir="$domain_work/predictions/$DATASET_NAME/imagesTs_generate_care26_test_cascade"
  local pp_dir="$domain_work/predictions/$DATASET_NAME/imagesTs_generate_care26_test_cascade_PP"
  local cascade_model_dir="$nnUNet_results/$DATASET_NAME/${TRAINER}__nnUNetPlans__${CASCADE_CONFIG}"

  mkdir -p "$OUTPUT_DIR/LiSeg_pred" "$images_ts" "$nnUNet_preprocessed" "$TMPDIR" "$lowres_pred_dir" "$pred_dir"
  rm -rf "$images_ts"/* "$domain_work/predictions"
  mkdir -p "$lowres_pred_dir" "$pred_dir"

  printf '[entrypoint] domain=%s cases=%s model_root=%s cascade_tta=%s\n' "$domain" "$case_count" "$model_root" "$tta_mode"
  python /workspace/app/prepare_input.py \
    --input-dir "$split_input" \
    --images-ts "$images_ts" \
    --mapping-json "$CARE26_PRED_MAPPING_JSON"

  printf '[entrypoint] %s lowres: %s/%s folds=%s\n' "$domain" "$LOWRES_CONFIG" "$LOWRES_CHECKPOINT" "$FOLDS"
  CARE26_TTA_MODE=off nnUNetv2_predict \
    -i "$images_ts" \
    -o "$lowres_pred_dir" \
    -d "$DATASET_ID" \
    -tr "$TRAINER" \
    -c "$LOWRES_CONFIG" \
    -f $FOLDS \
    -chk "$LOWRES_CHECKPOINT" \
    -device cuda

  printf '[entrypoint] %s cascade: %s/%s folds=%s tta=%s\n' "$domain" "$CASCADE_CONFIG" "$CASCADE_CHECKPOINT" "$FOLDS" "$tta_mode"
  CARE26_TTA_MODE="$tta_mode" nnUNetv2_predict \
    -i "$images_ts" \
    -o "$pred_dir" \
    -d "$DATASET_ID" \
    -tr "$TRAINER" \
    -c "$CASCADE_CONFIG" \
    -f $FOLDS \
    -chk "$CASCADE_CHECKPOINT" \
    -prev_stage_predictions "$lowres_pred_dir" \
    --save_probabilities \
    -device cuda

  local postprocess_pkl="$cascade_model_dir/crossval_results_folds_0_1_2_3_4/postprocessing.pkl"
  local postprocess_plans="$cascade_model_dir/crossval_results_folds_0_1_2_3_4/plans.json"
  local postprocess_input="$pred_dir"
  if [[ -f "$postprocess_pkl" && -f "$postprocess_plans" ]]; then
    printf '[entrypoint] %s applying nnU-Net postprocessing\n' "$domain"
    nnUNetv2_apply_postprocessing \
      -i "$pred_dir" \
      -o "$pp_dir" \
      -pp_pkl_file "$postprocess_pkl" \
      -np 8 \
      -plans_json "$postprocess_plans"
    postprocess_input="$pp_dir"
  else
    printf '[entrypoint] %s no crossval postprocessing found, using raw cascade predictions\n' "$domain"
  fi

  python /workspace/app/care26_export_val_predictions.py \
    --mapping-json "$CARE26_PRED_MAPPING_JSON" \
    --pred-dir "$postprocess_input" \
    --out-dir "$OUTPUT_DIR/LiSeg_pred" \
    --connectivity "$CONNECTIVITY"
}

# ID uses the first-submission model weights with TTA disabled to protect ID Dice.
run_domain "id" "$WORK_DIR/input_id" "$WORK_DIR/id" "/workspace/models_id" "$CARE26_ID_TTA_MODE"
# OOD uses the second-submission checkpoint/inference recipe with SicTTA enabled.
run_domain "ood" "$WORK_DIR/input_ood" "$WORK_DIR/ood" "/workspace/models" "$CARE26_OOD_TTA_MODE"

printf '[entrypoint] done: %s\n' "$OUTPUT_DIR/LiSeg_pred"
