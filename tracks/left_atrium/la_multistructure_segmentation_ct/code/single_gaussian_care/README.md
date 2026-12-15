# Single Gaussian CARE baseline (LA CT)

One peak-normalized Gaussian per class, four enhanced CT channels (background,
LA, LAA, pulmonary veins), followed by saved global Z-score and NoNormalization
in nnUNet. This is the original single-Gaussian method, not the GMM extension.
The training source retains Dice+CE, boundary loss, and Mean Teacher consistency.
All five completed folds (0–4) are packaged for inference. The training entry point defaults to fold0 and does not start other folds.

## Environment

Install `requirements.txt` in a Python 3.11 environment with matching CUDA PyTorch.
For exact training compatibility, apply `nnunet_compat.patch` to the pinned
nnUNet source checkout before installing it editable. The patch preserves the
server's external trainer lookup and student/teacher resume checkpoint handling.
No CARE data, case lists, individual metrics, predictions, or raw training logs are included. Sanitized aggregate training logs are provided below.

## Fixed-weight inference

The deployable model folder must contain plans.json, dataset.json,
and fold_0 through fold_4/checkpoint_final.pth. All five selected inference-only
weights are available through Git LFS under `../../weights/single_gaussian_care/`.
Run `git lfs pull` after cloning. SHA-256 values and provenance are recorded in
configs/provenance.json and the repository-wide artifacts/weights.manifest.yaml.
The user explicitly authorized public weight release on2026-12-15.

```bash
python infer.py --input /input --output /output --model /opt/model --folds 0,1,2,3,4
```

Input: flat directory of raw single-channel CT `.nii.gz` files, optionally with
`_0000` suffix. Input CT intensity units must match the original 0–4095 convention;
do not silently convert to HU or apply CT clipping. Labels are 0/1/2/3 as defined
in configs/dataset.json. Optional `--postprocess` retains the largest 26-connected
component of the union foreground. Outputs preserve input names and image geometry.
No network requests, gradient updates, or CoTTA occur during inference.

## Training reproduction

Prepare authorized local Dataset505_normalization with these saved Gaussian and
global Z-score parameters. Preserve the original four channels and the bundled
3d_fullres plans (patch112x112x192, global labeled batch2). Provide the local
split file and unlabeled image pool; restricted case lists are deliberately absent.
The trainer creates the unlabeled preprocessing view through mT_Dataset.py.

```bash
python train.py --workdir /local/experiment --gpus 0,1
```

This runs only fold0 for 500 epochs; pass `--resume` only with an appropriate
student+teacher latest checkpoint. Exact historical split reproduction requires
the approved local split file, which is not distributed here. No new training
was performed for this upload.

## Competition scope

The repository's competition notes report that hidden-test inference must be
offline and must not train or update weights. CoTTA is therefore excluded from
this inference entry point. This source upload is not an official Docker
submission or a tested competition-ready container. Official web pages could not
be reached during this packaging pass; consult docs/CARE_2026.md and confirm
current track instructions before an official submission.

## Historical evaluation limitation

The original single-Gaussian projection and shared normalization were prepared
before segmentation fold splitting. Fold-validation scores therefore do not
constitute independent validation of the entire preprocessing-and-training
pipeline. This upload preserves the historical method and does not re-estimate
parameters or claim new benchmark results.

Repository visibility was verified as public on2026-12-15. All five binary
checkpoints were released with explicit user authorization and are tracked by Git LFS.

## Historical training logs

Sanitized epoch-level training logs for folds0–4 are in reports/training/. Only
aggregate loss, Dice, learning rate, timing and epoch events are retained. No
case identifiers, image geometry, paths, arrays, labels or per-case predictions
are retained. These are available historical log segments: folds0/1 cover
epochs100–499, fold2 covers31–499, and folds3/4 cover0–499. All exported final
checkpoints nevertheless report epoch500. Source-log hashes and segment ranges
are recorded in reports/training/provenance.json.
