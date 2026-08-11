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

Weights and nnU-Net result folders are external artifacts and are not committed
to this source repository.
