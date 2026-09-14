# CT Branch

The selected CT route is:

1. STU-Net1000 uniform 5-fold inference.
2. CT legacy post-processing.
3. Baseline CT uniform 5-fold donor, RA add-only fusion.
4. CT legacy post-processing again.
5. Restore official label values and run sanity checks.

Key files:

- `../code/track4_wholeheart/scripts/predict_ct_final_stu_ra.sh`
- `../code/track4_wholeheart/scripts/postprocess_predictions.py`
- `../code/track4_wholeheart/scripts/fuse_selected_labels.py`
- `../code/track4_wholeheart/scripts/restore_label_values.py`
- `../code/track4_wholeheart/scripts/check_prediction_sanity.py`
- `../code/track4_wholeheart/scripts/analyze_ct_reliability_for_paper.py`
- `../code/track4_wholeheart/nnunet_extensions/STUNetTrainerCARE.py`

Weights and nnU-Net result folders are external artifacts and are not committed
to this source repository.

`STUNetTrainerCARE.py` is an inference-only compatibility trainer for the
released STU-Net1000 CT checkpoints. It reconstructs the residual STU-Net base
architecture used by the archived weights so validation and manuscript
ablations can be rerun without depending on the original deleted server image.

## Paper experiment recovery

The original inference results, OOF predictions, probability maps, and CARE
data are external artifacts. When those artifacts are restored on a server, use
`analyze_ct_reliability_for_paper.py` to regenerate the manuscript evidence
tables from case-level metric CSV files:

```bash
python code/track4_wholeheart/scripts/analyze_ct_reliability_for_paper.py \
  --case-csv nnunet_legacy=/path/to/nnunet_legacy_case.csv \
  --case-csv primary_legacy=/path/to/primary_legacy_case.csv \
  --case-csv final_pipeline=/path/to/final_pipeline_case.csv \
  --primary-run primary_legacy \
  --donor-run nnunet_legacy \
  --final-run final_pipeline \
  --output-dir /path/to/paper_ct_analysis
```

If prediction masks and GT segmentations are available, add `--pred-dir` and
`--gt-dir` arguments to export RA false-positive/false-negative volume
profiles for qualitative error analysis. This supports the revised paper
framing of structure-level reliability routing rather than a hand-written
single-structure patch.
