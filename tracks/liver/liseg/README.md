# CARE26 LiSeg v3 hybrid Docker

Routing rule:
- In-domain cases: all cases except Vendor_C / suffix -C. Uses first-submission docker_ws model weights under `/workspace/models_id` and disables cascade-stage TTA (`CARE26_ID_TTA_MODE=off`).
- OOD cases: `Vendor_C` directory or case id ending with `-C`. Uses v2 model weights under `/workspace/models` and enables SicTTA (`CARE26_OOD_TTA_MODE=sictta_all`, `CARE26_SICTTA_LR=1e-5`).

Output remains `/output/LiSeg_pred/<case>/GED4_pred.nii.gz`.
