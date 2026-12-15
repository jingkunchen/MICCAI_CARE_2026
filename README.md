# MICCAI CARE 2026

Development repository for our MICCAI CARE 2026 work.

Visibility checked through the GitHub API on 2026-12-15: **public**. Do not
assume that files pushed here are restricted to team members. In particular,
model-weight publication requires confirmation of sharing permission under
the CARE data agreement as described below.

## Repository scope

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

## Suggested layout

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

## Model weights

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

## Safety checklist before pushing

1. Before committing, run `python3 scripts/check_repository_safety.py --staged`.
2. Before pushing, run `python3 scripts/check_repository_safety.py --all`.
3. Run `git status --short` and inspect every staged path, including forced additions.
4. Confirm no CARE data, predictions, credentials, tokens, or private keys are staged.
5. Confirm model files are listed by `git lfs ls-files`.
6. Update the weight manifest and verify each checksum.
7. Grant repository access only to approved team members.

## Official resources

- [CARE 2026 website](https://zmic.org.cn/care_2026/)
- [FAQ](https://www.zmic.org.cn/care_2026/faq/)
- [Validation submission instructions](https://www.zmic.org.cn/care_2026/valid_submission/)
- [Paper submission instructions](https://zmic.org.cn/care_2026/paper_submission/)
- [Data access agreement](https://zmic.org.cn/flask/download/Agreement_CARE_Username.pdf/)
