#!/usr/bin/env python3
"""Prepare old-anchor and prior-model nnU-Net inputs from CARE MyoPS validation/test data."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    return parser.parse_args()


def discover_cases(root: Path) -> dict[str, dict[str, Path]]:
    cases = {}
    for lge in sorted(root.rglob("Case*_LGE.nii.gz")):
        case_id = lge.name[: -len("_LGE.nii.gz")]
        if case_id in cases:
            raise RuntimeError(f"Duplicate case id {case_id}: {lge}")
        modalities = {
            "LGE": lge,
            "T2": lge.with_name(f"{case_id}_T2.nii.gz"),
            "C0": lge.with_name(f"{case_id}_C0.nii.gz"),
        }
        missing = [str(path) for path in modalities.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{case_id} missing modalities: {missing}")
        cases[case_id] = modalities
    if not cases:
        raise FileNotFoundError(f"No Case*_LGE.nii.gz found below {root}")
    return cases


def main() -> None:
    args = parse_args()
    dirs = {
        name: args.work_dir / name
        for name in ("scar_old", "edema_old", "scar_prior", "edema_prior")
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    mapping = {}
    for case_id, paths in discover_cases(args.input_root).items():
        shutil.copy2(paths["LGE"], dirs["scar_old"] / f"{case_id}_0000.nii.gz")
        shutil.copy2(paths["LGE"], dirs["scar_prior"] / f"{case_id}_0000.nii.gz")
        for channel, modality in enumerate(("LGE", "T2", "C0")):
            shutil.copy2(paths[modality], dirs["edema_old"] / f"{case_id}_{channel:04d}.nii.gz")
            shutil.copy2(paths[modality], dirs["edema_prior"] / f"{case_id}_{channel:04d}.nii.gz")
        mapping[case_id] = {name: str(path) for name, path in paths.items()}
        print(f"Prepared inference inputs: {case_id}")

    args.mapping.parent.mkdir(parents=True, exist_ok=True)
    with open(args.mapping, "w", encoding="utf-8") as file:
        json.dump(mapping, file, indent=2)
    print(f"Prepared {len(mapping)} cases in {args.work_dir}")


if __name__ == "__main__":
    main()
