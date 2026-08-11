from __future__ import annotations

from pathlib import Path


TRACK4_ROOT = Path("/workspace/track4_wholeheart")
DATASET_ROOT = TRACK4_ROOT / "DATASET"


REQUIRED_SCRIPTS = [
    "convert_to_nnunet.py",
    "predict_ct_final_stu_ra.sh",
    "predict_mr_final_roi_mae_grata.sh",
    "predict_mr_aomyo_roi.sh",
    "predict_grata_lite.py",
    "fuse_mr_roi_mae_labels.sh",
    "postprocess_predictions.py",
    "restore_label_values.py",
    "check_prediction_sanity.py",
]

REQUIRED_MODELS = {
    "ct_baseline": (
        DATASET_ROOT
        / "nnUNet_result"
        / "Dataset401_CARE2026_WholeHeart_CT"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres",
        "checkpoint_final.pth",
    ),
    "ct_stu1000": (
        DATASET_ROOT
        / "nnUNet_result_stunet"
        / "Dataset401_CARE2026_WholeHeart_CT"
        / "STUNetTrainer_base_ft_1000epochs__nnUNetPlans__3d_fullres",
        "checkpoint_final.pth",
    ),
    "mr_baseline": (
        DATASET_ROOT
        / "nnUNet_result"
        / "Dataset402_CARE2026_WholeHeart_MR"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres",
        "checkpoint_final.pth",
    ),
    "mr_ao_roi": (
        DATASET_ROOT
        / "nnUNet_result"
        / "Dataset452_CARE2026_MR_AO_ROIRefine"
        / "nnUNetTrainerWholeHeartAug__nnUNetPlans__3d_fullres",
        "checkpoint_best.pth",
    ),
    "mr_myo_roi": (
        DATASET_ROOT
        / "nnUNet_result"
        / "Dataset453_CARE2026_MR_Myo_ROIRefine"
        / "nnUNetTrainerWholeHeartAug__nnUNetPlans__3d_fullres",
        "checkpoint_best.pth",
    ),
    "mr_mae": (
        DATASET_ROOT
        / "nnUNet_result_mae"
        / "Dataset402_CARE2026_WholeHeart_MR"
        / "PretrainedTrainer__ptPlans__ResEncL_OpenMind_MAE____Spacing__1.00_0.89_0.89___Norm__Z__3d_fullres",
        "checkpoint_final.pth",
    ),
}


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise SystemExit(f"missing {label}: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise SystemExit(f"missing {label}: {path}")


def check_model(name: str, model_dir: Path, checkpoint_name: str) -> None:
    require_dir(model_dir, f"{name} model dir")
    require_file(model_dir / "plans.json", f"{name} plans.json")
    require_file(model_dir / "dataset.json", f"{name} dataset.json")
    present = []
    for fold in range(5):
        checkpoint = model_dir / f"fold_{fold}" / checkpoint_name
        require_file(checkpoint, f"{name} fold_{fold} {checkpoint_name}")
        present.append(f"fold_{fold}")
    print(f"{name}: {model_dir} ({checkpoint_name}; {', '.join(present)})")


def main() -> None:
    require_dir(TRACK4_ROOT, "TRACK4_ROOT")
    for script in REQUIRED_SCRIPTS:
        require_file(TRACK4_ROOT / "scripts" / script, f"script {script}")
    for name, (model_dir, checkpoint_name) in REQUIRED_MODELS.items():
        check_model(name, model_dir, checkpoint_name)
    print("[artifact-preflight] OK")


if __name__ == "__main__":
    main()
