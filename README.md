# ![Team Monster · MICCAI CARE 2026](docs/assets/team-monster-care-2026.jpg)

<p align="center">
  <strong>Best Performance Award</strong> · Left atrial multi-structure segmentation (CT)<br>
  <strong>Best Paper Runner-up Award</strong> · AGSW-LAMS
</p>

<p align="center">
  <a href="#papers-and-code">Papers &amp; code</a> &nbsp;·&nbsp;
  <a href="#official-test-leaderboard">Leaderboard</a> &nbsp;·&nbsp;
  <a href="https://www.zmic.org.cn/care_2026/award/">Official awards</a> &nbsp;·&nbsp;
  <a href="https://www.zmic.org.cn/care_2026/">Challenge site</a>
</p>

## Papers and code

**Left Atrium** · CT multi-structure segmentation\
[AGSW-LAMS paper](https://papers.miccai.org/miccai-2026-sat/CARE_022.html) · [Single-Gaussian baseline](tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/) · [Five-fold weights](tracks/left_atrium/la_multistructure_segmentation_ct/weights/) · [Training logs](tracks/left_atrium/la_multistructure_segmentation_ct/code/single_gaussian_care/reports/training/)

**Liver** · Contrast-enhanced MRI\
[CIRSeg paper](https://papers.miccai.org/miccai-2026-sat/CARE_030.html) · [LiSeg code](tracks/liver/liseg/) · [arXiv](https://arxiv.org/abs/2610.09784)

**Whole Heart** · CT and MRI\
[MRI whole-heart paper](https://papers.miccai.org/miccai-2026-sat/CARE_029.html) · [CT and MRI code](tracks/whole_heart/whole_heart_segmentation/)

**Myocardium** · Scar and edema segmentation\
[MyoPS paper](https://papers.miccai.org/miccai-2026-sat/CARE_047.html) · Official validation results

<details>
<summary>Full paper titles and citations</summary>

- Wang et al., [AGSW-LAMS: Adaptive Gaussian Soft Windowing for Left Atrial Multi-Structure Segmentation](https://papers.miccai.org/miccai-2026-sat/CARE_022.html).
- Xu et al., [CIRSeg: Coarse-to-Fine Intensity-Robust Liver Segmentation with Source-Free Continual Test-Time Adaptation](https://papers.miccai.org/miccai-2026-sat/CARE_030.html).
- Wang et al., [Decoupling Supervision and Recoupling Context: Reliability-Aware Soft-Prior Learning for Myocardial Scar and Edema Segmentation](https://papers.miccai.org/miccai-2026-sat/CARE_047.html).
- Du et al., [Structure-Reliability-Guided ROI and Donor Fusion for Multi-Center MR Whole-Heart Segmentation](https://papers.miccai.org/miccai-2026-sat/CARE_029.html).

The MICCAI Open Access pages provide BibTeX citations.

</details>

## Official test leaderboard

| Track | Task | Position |
| --- | --- | ---: |
| [CARE-Left Atrium](https://zmic.org.cn/care_2026/track_leftatrium/#leaderboards) | CT multi-structure<br>MRI cavity<br>MRI scar | **1 / 6**<br>4 / 4<br>6 / 9 |
| [CARE-Liver](https://www.zmic.org.cn/care_2026/track_liver/#leaderboards) | Contrast-enhanced LiSeg | **2 / 14** |
| [CARE-Whole Heart](https://zmic.org.cn/care_2026/track_wholeheart/#leaderboards) | MRI segmentation<br>CT segmentation | **3 / 14**<br>5 / 14 |

Positions follow the published leaderboard order. Totals count the entries shown for each task.

<details>
<summary>Test metrics</summary>

| Task | Reported metrics |
| --- | --- |
| Left atrial multi-structure segmentation · CT | Dice 0.9549 · HD 9.2957 mm |
| Left atrial cavity segmentation · MRI | Dice 0.8299 · HD 20.3099 mm |
| Left atrial scar quantification · MRI | ACC 0.6562 · G-DSC 0.3710 · SEN 0.3124 |
| Contrast-enhanced LiSeg | In-domain: Dice 0.9713, HD 20.1800 mm · Out-of-domain: Dice 0.9797, HD 11.3600 mm |
| Whole-heart segmentation · MRI | Whole-heart Dice 0.9005 · HD 21.0346 mm |
| Whole-heart segmentation · CT | Whole-heart Dice 0.9394 · HD 12.0265 mm |

</details>

## Repository guide

[Browse the track directories](tracks/) · [Competition notes](docs/CARE_2026.md)

<details>
<summary>Repository layout, data handling, and contributor checks</summary>

### Repository scope

This repository is public. Model-weight releases require sharing permission under the CARE data agreement.

- Source code, configurations, tests, and Docker files
- Reproducible experiment metadata and evaluation summaries
- Selected final/best model weights through Git LFS
- One directory per track, with one directory per official task
- Competition notes in [`docs/CARE_2026.md`](docs/CARE_2026.md)

CARE images, labels, patient-level metadata, validation predictions, and test
outputs must not be committed. The CARE data agreement limits access to approved
people and non-commercial scientific research; a private GitHub repository does
not replace those restrictions. Ignore rules reduce accidental additions but can
be bypassed, so every push also requires review and a safety scan.

### Repository layout

```text
tracks/
├── left_atrium/
│   ├── la_scar_quantification_mri/
│   ├── la_cavity_segmentation_mri/
│   └── la_multistructure_segmentation_ct/
├── liver/
│   ├── lifs/
│   └── liseg/
├── myocardium/
│   ├── myops/
│   └── cinemyops/
└── whole_heart/
    └── whole_heart_segmentation/
        ├── ct/
        └── mr/

artifacts/     Cross-task manifests and checksums, not generated binaries
docs/          Competition and engineering notes
scripts/       Repository-wide utilities and submission adapters
data/          Local-only CARE data; only data/README.md is tracked
```

Each task directory owns its code, configurations, tests, and `weights/`
directory. Create implementation subdirectories only when real files are added.
Whole Heart remains one official task; `ct/` and `mr/` are modality-specific
evaluation branches beneath it.

### Model weights

Common checkpoint extensions inside each
`tracks/<track>/<task>/weights/` directory are preconfigured for Git LFS in
`.gitattributes`. Before adding a weight file, every contributor should install
and initialize Git LFS:

```bash
brew install git-lfs
git lfs install
```

Keep only selected deployable weights in the owning task's `weights/` directory,
record their SHA-256 and provenance in `artifacts/weights.manifest.yaml`, and do
not commit per-epoch checkpoints or optimizer state. For very large or
frequently changing weights, use access-controlled object storage and keep only
the versioned manifest here.
Do not upload a weight if it contains reversible patient information or if its
sharing status under the data agreement has not been confirmed. Removing a Git
LFS pointer later does not by itself guarantee that the remote object is erased.

After cloning, fetch weights before building the offline test image:

```bash
git lfs pull
```

Build the test container as an offline, self-contained image whose checkpoint
and runtime dependencies are already present. The current Left Atrium, Liver,
and Whole Heart instructions explicitly require no network access; always check
the latest instructions for the selected track.

### Safety checklist before pushing

1. Before committing, run `python3 scripts/check_repository_safety.py --staged`.
2. Before pushing, run `python3 scripts/check_repository_safety.py --all`.
3. Run `git status --short` and inspect every staged path, including forced additions.
4. Confirm no CARE data, predictions, credentials, tokens, or private keys are staged.
5. Confirm model files are listed by `git lfs ls-files`.
6. Update the weight manifest and verify each checksum.
7. Grant repository access only to approved team members.

### Official resources

- [CARE 2026 website](https://zmic.org.cn/care_2026/)
- [FAQ](https://www.zmic.org.cn/care_2026/faq/)
- [Validation submission instructions](https://www.zmic.org.cn/care_2026/valid_submission/)
- [Paper submission instructions](https://zmic.org.cn/care_2026/paper_submission/)
- [Data access agreement](https://zmic.org.cn/flask/download/Agreement_CARE_Username.pdf/)

</details>
