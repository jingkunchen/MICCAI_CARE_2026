#!/usr/bin/env python3
"""Fuse binary Scar and Edema predictions into CARE challenge labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nifti_io import read_flat_data, write_flat_like


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scar-dir", type=Path, required=True)
    parser.add_argument("--edema-dir", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.mapping, encoding="utf-8") as file:
        mapping = json.load(file)

    completed = 0
    for case_id in sorted(mapping):
        scar_path = args.scar_dir / f"{case_id}.nii.gz"
        edema_path = args.edema_dir / f"{case_id}.nii.gz"
        scar_flat, scar_info = read_flat_data(scar_path)
        edema_flat, edema_info = read_flat_data(edema_path)
        if scar_info["shape"] != edema_info["shape"]:
            raise ValueError(f"Scar/Edema shape mismatch for {case_id}")

        scar = np.rint(scar_flat).astype(np.int64) == 1
        edema = np.rint(edema_flat).astype(np.int64) == 1
        fused = np.zeros(scar.shape, dtype=np.uint16)
        fused[edema] = 1220
        fused[scar] = 2221

        output_path = (
            args.output_dir
            / "MyoPS"
            / "Anonymous Center"
            / case_id
            / f"{case_id}_pred.nii.gz"
        )
        write_flat_like(scar_path, output_path, fused, dtype=np.uint16)
        completed += 1
        print(
            f"Fused {case_id}: scar={int(scar.sum())}, "
            f"edema={int(np.count_nonzero(fused == 1220))}"
        )
    print(f"Fused {completed} cases into {args.output_dir}")


if __name__ == "__main__":
    main()
