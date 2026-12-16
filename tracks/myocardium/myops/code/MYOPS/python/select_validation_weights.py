#!/usr/bin/env python3
"""Select old-vs-cascade probability ensemble weights on fold validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from probability_utils import load_nifti_xyz, load_probabilities_xyz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for task in ("scar", "edema"):
        parser.add_argument(f"--{task}-old-dir", type=Path, required=True)
        parser.add_argument(f"--{task}-cascade-dir", type=Path, required=True)
        parser.add_argument(f"--{task}-labels-dir", type=Path, required=True)
    parser.add_argument("--weights", default="0,0.15,0.3,0.45,0.6,0.75,1")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--env-output", type=Path, required=True)
    return parser.parse_args()


def dice(prediction: np.ndarray, target: np.ndarray) -> float:
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return 1.0
    return 2.0 * float(np.count_nonzero(prediction & target)) / denominator


def surface(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    return mask ^ ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1))


def hausdorff(prediction: np.ndarray, target: np.ndarray, spacing: tuple[float, ...]) -> float:
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return float(np.sqrt(sum(((size - 1) * step) ** 2 for size, step in zip(prediction.shape, spacing))))
    prediction_surface = surface(prediction)
    target_surface = surface(target)
    distance_to_target = ndi.distance_transform_edt(~target_surface, sampling=spacing)
    distance_to_prediction = ndi.distance_transform_edt(~prediction_surface, sampling=spacing)
    return float(
        max(
            distance_to_target[prediction_surface].max(initial=0),
            distance_to_prediction[target_surface].max(initial=0),
        )
    )


def evaluate_task(old_dir: Path, cascade_dir: Path, labels_dir: Path, weights: list[float]) -> dict:
    cases = sorted(path.stem for path in old_dir.glob("*.npz"))
    if not cases:
        raise FileNotFoundError(f"No validation probabilities in {old_dir}")

    loaded = []
    for case_id in cases:
        old_hard = old_dir / f"{case_id}.nii.gz"
        cascade_hard = cascade_dir / f"{case_id}.nii.gz"
        label_path = labels_dir / f"{case_id}.nii.gz"
        for path in (old_hard, old_dir / f"{case_id}.npz", cascade_hard, cascade_dir / f"{case_id}.npz", label_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        old_probability = load_probabilities_xyz(old_dir / f"{case_id}.npz", old_hard)
        cascade_probability = load_probabilities_xyz(cascade_dir / f"{case_id}.npz", cascade_hard)
        label_xyz, label_info = load_nifti_xyz(label_path)
        loaded.append(
            (
                case_id,
                old_probability,
                cascade_probability,
                np.rint(label_xyz).astype(np.int64) == 1,
                tuple(float(value) for value in label_info["pixdim"]),
            )
        )

    results = []
    for weight in weights:
        dice_values = []
        hd_values = []
        for _, old_probability, cascade_probability, target, spacing in loaded:
            prediction = np.argmax((1 - weight) * old_probability + weight * cascade_probability, axis=0) == 1
            dice_values.append(dice(prediction, target))
            hd_values.append(hausdorff(prediction, target, spacing))
        results.append(
            {
                "cascade_weight": weight,
                "mean_dice": float(np.mean(dice_values)),
                "mean_hd_mm": float(np.mean(hd_values)),
            }
        )

    selected = sorted(results, key=lambda item: (-round(item["mean_dice"], 4), item["mean_hd_mm"]))[0]
    return {
        "num_cases": len(loaded),
        "results": results,
        "selected_cascade_weight": selected["cascade_weight"],
        "selected_mean_dice": selected["mean_dice"],
        "selected_mean_hd_mm": selected["mean_hd_mm"],
    }


def main() -> None:
    args = parse_args()
    weights = [float(value) for value in args.weights.split(",")]
    if any(value < 0 or value > 1 for value in weights):
        raise ValueError("All weights must be in [0, 1]")

    report = {}
    for task in ("scar", "edema"):
        report[task] = evaluate_task(
            getattr(args, f"{task}_old_dir"),
            getattr(args, f"{task}_cascade_dir"),
            getattr(args, f"{task}_labels_dir"),
            weights,
        )
        result = report[task]
        print(
            f"{task}: selected cascade weight {result['selected_cascade_weight']:.2f}, "
            f"Dice={result['selected_mean_dice']:.4f}, HD={result['selected_mean_hd_mm']:.4f} mm"
        )
        for row in result["results"]:
            print(f"  w={row['cascade_weight']:.2f}: Dice={row['mean_dice']:.4f}, HD={row['mean_hd_mm']:.4f}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    args.env_output.write_text(
        "\n".join(
            (
                f"SCAR_CASCADE_WEIGHT={report['scar']['selected_cascade_weight']}",
                f"EDEMA_CASCADE_WEIGHT={report['edema']['selected_cascade_weight']}",
                "",
            )
        ),
        encoding="utf-8",
    )
    print(f"Report: {args.report}")
    print(f"Selected weights: {args.env_output}")


if __name__ == "__main__":
    main()
