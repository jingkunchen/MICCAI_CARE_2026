#!/usr/bin/env python3
"""Append prior probabilities to inference inputs for cascade lesion models."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from nifti_io import write_flat_like
from probability_utils import prior_channels_from_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--scar-output-dir", type=Path, required=True)
    parser.add_argument("--edema-output-dir", type=Path, required=True)
    parser.add_argument("--scar-prior-dir", type=Path, required=True)
    parser.add_argument("--edema-prior-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.mapping, encoding="utf-8") as file:
        mapping = json.load(file)
    args.scar_output_dir.mkdir(parents=True, exist_ok=True)
    args.edema_output_dir.mkdir(parents=True, exist_ok=True)

    for case_id, paths in sorted(mapping.items()):
        lge = Path(paths["LGE"])
        t2 = Path(paths["T2"])
        c0 = Path(paths["C0"])

        scar_myo, scar_lesion = prior_channels_from_prediction(args.scar_prior_dir, case_id)
        shutil.copy2(lge, args.scar_output_dir / f"{case_id}_0000.nii.gz")
        write_flat_like(lge, args.scar_output_dir / f"{case_id}_0001.nii.gz", scar_myo.ravel(order="F"), dtype=np.float32)
        write_flat_like(lge, args.scar_output_dir / f"{case_id}_0002.nii.gz", scar_lesion.ravel(order="F"), dtype=np.float32)

        edema_myo, edema_lesion = prior_channels_from_prediction(args.edema_prior_dir, case_id)
        for channel, source in enumerate((lge, t2, c0)):
            shutil.copy2(source, args.edema_output_dir / f"{case_id}_{channel:04d}.nii.gz")
        write_flat_like(lge, args.edema_output_dir / f"{case_id}_0003.nii.gz", edema_myo.ravel(order="F"), dtype=np.float32)
        write_flat_like(lge, args.edema_output_dir / f"{case_id}_0004.nii.gz", edema_lesion.ravel(order="F"), dtype=np.float32)
        print(
            f"Prepared cascade input {case_id}: "
            f"scar_prior_max={float(scar_lesion.max()):.4f}, "
            f"edema_prior_max={float(edema_lesion.max()):.4f}"
        )

    print(f"Prepared cascade inference inputs for {len(mapping)} cases")


if __name__ == "__main__":
    main()
