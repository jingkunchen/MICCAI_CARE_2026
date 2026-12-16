# MR Branch

The selected MR route is:

1. Tuned AO/Myo ROI refinement.
2. MAE + GraTa-lite donor inference.
3. LV/RV/Myo/PA add-only fusion.
4. Lock AO/LA/RA from the tuned ROI baseline path.
5. Class-aware-HD post-processing.
6. Restore official label values and run sanity checks.

Key files:

- `../code/track4_wholeheart/scripts/predict_mr_final_roi_mae_grata.sh`
- `../code/track4_wholeheart/scripts/predict_mr_aomyo_roi.sh`
- `../code/track4_wholeheart/scripts/predict_grata_lite.py`
- `../code/track4_wholeheart/scripts/fuse_selected_labels.py`
- `../code/track4_wholeheart/scripts/postprocess_predictions.py`
- `../code/track4_wholeheart/scripts/restore_label_values.py`
- `../code/track4_wholeheart/scripts/check_prediction_sanity.py`

SicTTA-lite support is kept as an experiment-only path:

- `../code/track4_wholeheart/scripts/predict_sictta_lite.py`
- `../code/track4_wholeheart/scripts/run_mr_sictta_lite_fusion_oof.sh`

It is not enabled in the final Docker path by default.
