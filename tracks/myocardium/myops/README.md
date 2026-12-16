# Myocardial Pathology Segmentation (MyoPS)

The CARE-Myocardium track’s MyoPS task segments myocardial scar and edema from multi-sequence cardiac MRI. This release includes Chenxu Wang’s anatomy-cascade implementation for data preparation, nnU-Net training, validation, inference, and submission packaging.

[Challenge track](https://zmic.org.cn/care_2026/track_myocardium/) · [Paper](https://papers.miccai.org/miccai-2026-sat/CARE_047.html) · [BibTeX](../../../README.md#myops)

## Run the source pipeline

The source pipeline uses a Bash environment with nnU-Net v2, Python, NumPy, SciPy, and PyTorch. It expects local CARE training and inference data plus the scar and edema anchor datasets and checkpoints. Set the paths in the environment before running the [environment check](code/MYOPS/scripts/00_check_environment.sh). The supported variables and default paths are defined in [`common.sh`](code/MYOPS/common.sh).

[Source](code/MYOPS/) · [Pipeline entry point](code/MYOPS/run_all.sh) · [Release configuration](code/MYOPS/VERSION.json)

## Docker

The [Docker notes](docker.md) link to the Dockerfile and describe how to build the image and run inference.
