#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nifti_io import write_flat_like
from probability_utils import load_probabilities_xyz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-dir", type=Path, required=True)
    parser.add_argument("--cascade-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cascade-weight", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.cascade_weight <= 1:
        raise ValueError("cascade-weight must be in [0, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    old_probability_files = sorted(args.old_dir.glob("*.npz"))
    if not old_probability_files:
        raise FileNotFoundError(f"No .npz probabilities in {args.old_dir}")

    completed = 0
    for old_probability_path in old_probability_files:
        case_id = old_probability_path.stem
        old_hard = args.old_dir / f"{case_id}.nii.gz"
        cascade_probability = args.cascade_dir / old_probability_path.name
        cascade_hard = args.cascade_dir / old_hard.name
        for path in (old_hard, cascade_probability, cascade_hard):
            if not path.is_file():
                raise FileNotFoundError(path)

        old_probabilities = load_probabilities_xyz(old_probability_path, old_hard)
        cascade_probabilities = load_probabilities_xyz(cascade_probability, cascade_hard)
        if old_probabilities.shape != cascade_probabilities.shape:
            raise ValueError(
                f"Probability shape mismatch for {case_id}: "
                f"{old_probabilities.shape} vs {cascade_probabilities.shape}"
            )
        if old_probabilities.shape[0] != 2:
            raise ValueError(f"Expected binary probabilities for {case_id}")

        blended = (
            (1 - args.cascade_weight) * old_probabilities
            + args.cascade_weight * cascade_probabilities
        )
        segmentation_xyz = np.argmax(blended, axis=0).astype(np.uint8)
        write_flat_like(
            old_hard,
            args.output_dir / old_hard.name,
            segmentation_xyz.ravel(order="F"),
            dtype=np.uint8,
        )
        completed += 1
        print(
            f"Ensembled {case_id}: cascade_weight={args.cascade_weight:.3f}, "
            f"foreground={int(np.count_nonzero(segmentation_xyz))}"
        )

    print(f"Completed {completed} probability ensembles")


if __name__ == "__main__":
    main()
