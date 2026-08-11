#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOT="${INPUT_ROOT:-/input}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/output}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
TRACK4_ROOT="${TRACK4_ROOT:-${WORKSPACE_ROOT}/track4_wholeheart}"
DATASET_ROOT="${DATASET_ROOT:-${TRACK4_ROOT}/DATASET}"
PYTHON="${PYTHON:-/opt/conda/envs/track4_wholeheart/bin/python}"

export TRACK4_ROOT
export TRACK4_DATASET_ROOT="${DATASET_ROOT}"
export nnUNet_raw="${DATASET_ROOT}/nnUNet_raw"
export nnUNet_preprocessed="${DATASET_ROOT}/nnUNet_preprocessed"
export nnUNet_results="${DATASET_ROOT}/nnUNet_result"
export PATH="/opt/conda/envs/track4_wholeheart/bin:${PATH}"
export PYTHONPATH="${WORKSPACE_ROOT}:${PYTHONPATH:-}"

export MAE_CONDA_PREFIX="${MAE_CONDA_PREFIX:-/opt/conda/envs/track4_wholeheart_mae}"
export MAE_BIN_DIR="${MAE_BIN_DIR:-${MAE_CONDA_PREFIX}/bin}"
export MAE_NNUNET_ROOT="${MAE_NNUNET_ROOT:-${WORKSPACE_ROOT}/third_party/TaWald_nnUNet_nnssl}"
export MAE_NNUNET_RESULTS="${MAE_NNUNET_RESULTS:-${DATASET_ROOT}/nnUNet_result_mae}"
export MAE_PRETRAINED_ROOT="${MAE_PRETRAINED_ROOT:-${WORKSPACE_ROOT}/pretrained/MAE}"
export BASE_NNUNET_CONDA_PREFIX="${BASE_NNUNET_CONDA_PREFIX:-/opt/conda/envs/track4_wholeheart}"
export STU_NNUNET_ROOT="${STU_NNUNET_ROOT:-${WORKSPACE_ROOT}/external/STU-Net/nnUNet-2.2}"
export STU_NNUNET_RESULTS="${STU_NNUNET_RESULTS:-${DATASET_ROOT}/nnUNet_result_stunet}"
export STU_NNUNET_PREPROCESSED="${STU_NNUNET_PREPROCESSED:-${DATASET_ROOT}/nnUNet_preprocessed_stunet}"

if [[ "${RUN_DOCKER_PREFLIGHT:-1}" == "1" ]]; then
  "${PYTHON}" "${WORKSPACE_ROOT}/docker_preflight.py"
  "${PYTHON}" "${WORKSPACE_ROOT}/docker_artifact_preflight.py"
fi

CT_INPUT="${INPUT_ROOT}/ct_test"
MR_INPUT="${INPUT_ROOT}/mr_test"
CT_OUTPUT="${OUTPUT_ROOT}/ct_test"
MR_OUTPUT="${OUTPUT_ROOT}/mr_test"

if [[ ! -d "${CT_INPUT}" ]]; then
  echo "ERROR: missing CT input directory: ${CT_INPUT}" >&2
  exit 1
fi
if [[ ! -d "${MR_INPUT}" ]]; then
  echo "ERROR: missing MR input directory: ${MR_INPUT}" >&2
  exit 1
fi

mkdir -p "${CT_OUTPUT}" "${MR_OUTPUT}" "${DATASET_ROOT}/nnUNet_raw"

echo "CARE WholeHeart final Docker inference"
echo "input_root=${INPUT_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "track4_root=${TRACK4_ROOT}"
echo "dataset_root=${DATASET_ROOT}"
echo "ct_cases=$(find "${CT_INPUT}" -maxdepth 1 -name '*_image.nii.gz' | wc -l)"
echo "mr_cases=$(find "${MR_INPUT}" -maxdepth 1 -name '*_image.nii.gz' | wc -l)"

rm -rf \
  "${DATASET_ROOT}/nnUNet_raw/Dataset401_CARE2026_WholeHeart_CT/imagesTs" \
  "${DATASET_ROOT}/nnUNet_raw/Dataset402_CARE2026_WholeHeart_MR/imagesTs" \
  "${TRACK4_ROOT}/outputs/docker_ct_final" \
  "${TRACK4_ROOT}/outputs/docker_mr_final"

"${PYTHON}" "${TRACK4_ROOT}/scripts/convert_to_nnunet.py" \
  --task both \
  --dataset-root "${DATASET_ROOT}" \
  --ct-val-images "${CT_INPUT}" \
  --mr-val-images "${MR_INPUT}"

CT_MAPPING="${DATASET_ROOT}/nnUNet_raw/Dataset401_CARE2026_WholeHeart_CT/conversion_mapping.json"
MR_MAPPING="${DATASET_ROOT}/nnUNet_raw/Dataset402_CARE2026_WholeHeart_MR/conversion_mapping.json"
CT_IMAGES="${DATASET_ROOT}/nnUNet_raw/Dataset401_CARE2026_WholeHeart_CT/imagesTs"
MR_IMAGES="${DATASET_ROOT}/nnUNet_raw/Dataset402_CARE2026_WholeHeart_MR/imagesTs"

RUN_NAME=docker_ct_final \
OUTPUT_ROOT="${TRACK4_ROOT}/outputs/docker_ct_final" \
INPUT_DIR="${CT_IMAGES}" \
MAPPING_JSON="${CT_MAPPING}" \
PYTHON="${PYTHON}" \
GPU="${CT_GPU:-0}" \
SANITY_CHECK=1 \
OVERWRITE=1 \
  bash "${TRACK4_ROOT}/scripts/predict_ct_final_stu_ra.sh"

RUN_NAME=docker_mr_final \
OUTPUT_ROOT="${TRACK4_ROOT}/outputs/docker_mr_final" \
INPUT_DIR="${MR_IMAGES}" \
MAPPING_JSON="${MR_MAPPING}" \
PYTHON="${PYTHON}" \
GPU="${MR_GPU:-0}" \
MR_ROI_PRESET=tuned \
SANITY_CHECK=1 \
OVERWRITE=1 \
  bash "${TRACK4_ROOT}/scripts/predict_mr_final_roi_mae_grata.sh"

copy_predictions() {
  local src_dir="$1"
  local dst_dir="$2"
  local suffix_from="$3"
  local suffix_to="$4"
  rm -rf "${dst_dir}"
  mkdir -p "${dst_dir}"
  shopt -s nullglob
  for src in "${src_dir}"/*"${suffix_from}"; do
    local name
    name="$(basename "${src}")"
    cp -f "${src}" "${dst_dir}/${name/${suffix_from}/${suffix_to}}"
  done
  shopt -u nullglob
}

copy_predictions \
  "${TRACK4_ROOT}/outputs/docker_ct_final/official_labels" \
  "${CT_OUTPUT}" \
  "_label.nii.gz" \
  "_pred.nii.gz"

copy_predictions \
  "${TRACK4_ROOT}/outputs/docker_mr_final/official_labels" \
  "${MR_OUTPUT}" \
  "_label.nii.gz" \
  "_pred.nii.gz"

"${PYTHON}" - <<'PY'
from pathlib import Path
import os

input_root = Path(os.environ.get("INPUT_ROOT", "/input"))
output_root = Path(os.environ.get("OUTPUT_ROOT", "/output"))
checks = [
    ("ct", input_root / "ct_test", output_root / "ct_test", "CaseCTTest"),
    ("mr", input_root / "mr_test", output_root / "mr_test", "CaseMRTest"),
]
for name, in_dir, out_dir, prefix in checks:
    inputs = sorted(in_dir.glob("*_image.nii.gz"))
    outputs = sorted(out_dir.glob("*_pred.nii.gz"))
    bad = sorted(out_dir.glob("*_label.nii.gz"))
    print(f"{name}: inputs={len(inputs)} outputs={len(outputs)} bad_label={len(bad)}")
    if len(inputs) != len(outputs) or bad:
        raise SystemExit(f"Invalid {name} output count or naming")
    missing = []
    output_names = {p.name for p in outputs}
    for image in inputs:
        expected = image.name.replace("_image.nii.gz", "_pred.nii.gz")
        if expected not in output_names:
            missing.append(expected)
    if missing:
        raise SystemExit(f"Missing {name} outputs: {missing[:10]}")
PY

echo "CARE WholeHeart Docker inference complete."
