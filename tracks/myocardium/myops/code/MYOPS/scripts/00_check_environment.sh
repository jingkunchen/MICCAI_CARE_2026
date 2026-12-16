#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"

echo "CASCADE_DIR=${CASCADE_DIR}"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "nnUNet_raw=${nnUNet_raw}"
echo "nnUNet_preprocessed=${nnUNet_preprocessed}"
echo "nnUNet_results=${nnUNet_results}"
echo "TRAIN_ROOT=${TRAIN_ROOT}"
echo "INPUT_ROOT=${INPUT_ROOT}"

command -v nnUNetv2_plan_and_preprocess >/dev/null
command -v nnUNetv2_train >/dev/null
command -v nnUNetv2_predict >/dev/null

python - <<'PY'
import numpy, scipy
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
try:
    import torch
    print("torch", torch.__version__)
    print("cuda", torch.cuda.is_available())
    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
except Exception as e:
    print("torch check failed:", e)
PY

for path in \
  "${SCAR_OLD_RAW}/dataset.json" \
  "${EDEMA_OLD_RAW}/dataset.json" \
  "${SCAR_OLD_MODEL}/fold_0/${CHECKPOINT}" \
  "${EDEMA_OLD_MODEL}/fold_0/${CHECKPOINT}"; do
  if [ ! -e "${path}" ]; then
    echo "Missing required file: ${path}" >&2
    exit 2
  fi
done

if [ ! -d "${TRAIN_ROOT}" ]; then
  echo "Missing TRAIN_ROOT: ${TRAIN_ROOT}" >&2
  exit 2
fi
if [ ! -d "${INPUT_ROOT}" ]; then
  echo "Missing INPUT_ROOT: ${INPUT_ROOT}" >&2
  exit 2
fi

echo "Environment looks OK."
