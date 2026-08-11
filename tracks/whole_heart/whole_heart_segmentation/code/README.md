# Whole Heart Code Snapshot

`track4_wholeheart` is the source-code snapshot used for the CARE 2026 Whole
Heart CT/MR segmentation pipeline.

This directory intentionally excludes:

- raw and preprocessed datasets
- nnU-Net result folders
- model checkpoints and probability maps
- validation/test predictions
- packaged Docker archives

The final Docker entrypoint is under
`track4_wholeheart/docker/wholeheart_final/run_infer.sh`.
