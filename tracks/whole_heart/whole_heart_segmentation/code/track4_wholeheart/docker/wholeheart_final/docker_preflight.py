from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path


def require_dir(name: str, path: str | None) -> Path:
    if not path:
        raise SystemExit(f"missing environment variable: {name}")
    resolved = Path(path)
    if not resolved.is_dir():
        raise SystemExit(f"missing directory for {name}: {resolved}")
    print(f"{name}={resolved}")
    return resolved


def optional_dir(name: str, path: str | None) -> Path | None:
    if not path:
        print(f"{name}=<unset>")
        return None
    resolved = Path(path)
    if not resolved.is_dir():
        print(f"{name}=<missing optional dir: {resolved}>")
        return None
    print(f"{name}={resolved}")
    return resolved


def require_file(label: str, path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing {label}: {path}")
    print(f"{label}: {path}")


def run_python(label: str, python: Path, code: str, env: dict[str, str] | None = None) -> None:
    print(f"[preflight] {label}")
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run([str(python), "-c", code], check=True, env=merged_env)


def main() -> None:
    track4_root = require_dir("TRACK4_ROOT", os.environ.get("TRACK4_ROOT"))
    base_prefix = require_dir("BASE_NNUNET_CONDA_PREFIX", os.environ.get("BASE_NNUNET_CONDA_PREFIX"))
    mae_prefix = require_dir("MAE_CONDA_PREFIX", os.environ.get("MAE_CONDA_PREFIX"))
    mae_root = optional_dir("MAE_NNUNET_ROOT", os.environ.get("MAE_NNUNET_ROOT"))
    stu_root = require_dir("STU_NNUNET_ROOT", os.environ.get("STU_NNUNET_ROOT"))
    require_dir("MAE_NNUNET_RESULTS", os.environ.get("MAE_NNUNET_RESULTS"))
    require_dir("STU_NNUNET_RESULTS", os.environ.get("STU_NNUNET_RESULTS"))

    require_file("run_infer", Path("/workspace/run_infer.sh"))
    require_file("GraTa-lite script", track4_root / "scripts" / "predict_grata_lite.py")
    require_file("STU trainer", stu_root / "nnunetv2" / "training" / "nnUNetTrainer" / "STUNetTrainerCARE.py")

    base_python = base_prefix / "bin" / "python"
    mae_python = mae_prefix / "bin" / "python"
    require_file("base python", base_python)
    require_file("MAE python", mae_python)

    run_python(
        "base nnU-Net inference import",
        base_python,
        "import nnunetv2; print(nnunetv2.__file__); from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor; print(nnUNetPredictor)",
    )
    run_python(
        "STU nnU-Net path import",
        base_python,
        "import nnunetv2; print(nnunetv2.__file__); from nnunetv2.training.nnUNetTrainer.STUNetTrainerCARE import STUNetTrainer_base_ft_1000epochs; print(STUNetTrainer_base_ft_1000epochs)",
        {"PYTHONPATH": f"{stu_root}:/workspace"},
    )
    run_python(
        "MAE trainer plus GraTa-lite predictor import",
        mae_python,
        (
            "import sys; "
            "sys.path.insert(0, '/workspace/track4_wholeheart/scripts'); "
            "import nnunetv2; print('mae nnunet', nnunetv2.__file__); "
            "from nnunetv2.training.nnUNetTrainer.pretraining.pretrainedTrainer import PretrainedTrainer; print(PretrainedTrainer); "
            "import predict_grata_lite; "
            "predictor = predict_grata_lite.import_nnunet_predictor_compat(); "
            "print('predictor', predictor)"
        ),
        {"PYTHONPATH": f"{mae_root}:/workspace" if mae_root is not None else "/workspace"},
    )

    print("[preflight] OK")


if __name__ == "__main__":
    main()
