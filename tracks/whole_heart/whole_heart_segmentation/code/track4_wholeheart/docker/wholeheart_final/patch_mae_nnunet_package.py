from __future__ import annotations

import os
import shutil
from pathlib import Path

import nnunetv2


def first_package(prefix: Path) -> Path:
    matches = sorted(prefix.glob("lib/python*/site-packages/nnunetv2"))
    if not matches:
        raise SystemExit(f"Could not find nnunetv2 package under {prefix}")
    return matches[0]


def merge_missing(source: Path, destination: Path) -> tuple[int, int]:
    copied_files = 0
    created_dirs = 0
    for root, dirs, files in os.walk(source):
        root_path = Path(root)
        rel = root_path.relative_to(source)
        dst_root = destination / rel
        if not dst_root.exists():
            dst_root.mkdir(parents=True, exist_ok=True)
            created_dirs += 1
        for dirname in dirs:
            dst_dir = dst_root / dirname
            if not dst_dir.exists():
                dst_dir.mkdir(parents=True, exist_ok=True)
                created_dirs += 1
        for filename in files:
            src_file = root_path / filename
            dst_file = dst_root / filename
            if dst_file.exists():
                continue
            shutil.copy2(src_file, dst_file)
            copied_files += 1
    return copied_files, created_dirs


def main() -> None:
    base_pkg = Path(nnunetv2.__path__[0]).resolve()
    mae_prefix = Path(os.environ.get("MAE_CONDA_PREFIX", "/opt/conda/envs/track4_wholeheart_mae"))
    mae_pkg = first_package(mae_prefix).resolve()
    if base_pkg == mae_pkg:
        print(f"Base and MAE nnunetv2 package are identical: {base_pkg}")
        return
    copied_files, created_dirs = merge_missing(base_pkg, mae_pkg)
    print(f"Merged base nnU-Net package into MAE env: {base_pkg} -> {mae_pkg}")
    print(f"Created dirs: {created_dirs}; copied files: {copied_files}")


if __name__ == "__main__":
    main()
