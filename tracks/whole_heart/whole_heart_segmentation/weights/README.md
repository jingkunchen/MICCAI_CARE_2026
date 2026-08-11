# Weights: Whole Heart Segmentation

Selected deployable checkpoints for this task belong here through Git LFS.
Record whether each weight targets CT, MR, or both in the repository-wide
weight manifest.

For the current CARE 2026 whole-heart solution, deployable weights are stored
outside this GitHub repository in the Hugging Face model repository:

https://huggingface.co/DZW666/MICCAI_CARE_Challenge

Suggested remote layout:

- `whole_heart/weights/ct/`: CT baseline and STU-Net checkpoints.
- `whole_heart/weights/mr/`: MR baseline, ROI, and MAE checkpoints.
- `whole_heart/third_party/`: third-party code snapshots or compatibility
  patches required by the offline Docker build.
- `whole_heart/manifests/`: checksums and file inventories for reproducibility.

Use an environment variable such as `HF_TOKEN` for upload authentication. Never
write tokens into scripts, README files, Git history, or shell logs.
