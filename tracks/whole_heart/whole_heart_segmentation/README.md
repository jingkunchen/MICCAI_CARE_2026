# Whole Heart Segmentation

This folder contains the source-code snapshot for the CARE 2026 Whole Heart
segmentation submission. The implementation lives under
`code/track4_wholeheart`; raw data, predictions, probability maps, checkpoints,
and packaged Docker archives are intentionally not committed.

## Final validation pipeline

CT:

1. STU-Net1000 uniform 5-fold inference.
2. CT legacy post-processing.
3. Baseline CT uniform 5-fold donor, RA add-only fusion.
4. CT legacy post-processing again.
5. Restore official label values and run prediction sanity checks.

MR:

1. Tuned AO/Myo ROI refinement.
2. MAE + GraTa-lite donor inference.
3. LV/RV/Myo/PA add-only fusion.
4. Lock AO/LA/RA from the tuned ROI baseline path.
5. Class-aware-HD post-processing.
6. Restore official label values and run prediction sanity checks.

SicTTA-lite is included as an MR-only experiment wrapper but is not part of the
final Docker path because validation/OFF experiments showed it was effectively a
near no-op for the current model stack.

## Layout

- `code/track4_wholeheart/scripts`: conversion, inference, fusion,
  post-processing, evaluation, and sanity-check utilities.
- `code/track4_wholeheart/docker/wholeheart_final`: final Docker entrypoint and
  preflight checks.
- `code/track4_wholeheart/configs`: shared task label configuration.
- `ct`: CT branch notes.
- `mr`: MR branch notes.
- `weights`: placeholder for selected deployable checkpoints via Git LFS.

## Manuscript evidence utilities

The CT manuscript revision uses a structure-level reliability framing. The
helper script
`code/track4_wholeheart/scripts/analyze_ct_reliability_for_paper.py` rebuilds
paper-ready ablation, reliability-routing, and RA error-profile tables from
restored case-level metric CSV files. This script does not require retraining;
it is intended for recovering manuscript evidence after the external CARE
prediction artifacts and GT labels are restored on a server.

## External artifacts

Deployable weights and final Docker tarballs are managed outside normal Git.
If weights are added to this repository later, they should be placed under
`weights/` through Git LFS and documented in a manifest.

Current Hugging Face artifact targets:

- Model weights: https://huggingface.co/DZW666/MICCAI_CARE_Challenge
- Dataset packages: https://huggingface.co/datasets/DZW666/MICCAI_CARE_DATASETS

Do not commit Hugging Face access tokens, server credentials, raw data, model
weights, or Docker archives to this GitHub repository.
