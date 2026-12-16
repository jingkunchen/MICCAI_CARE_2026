#!/usr/bin/env python3
"""Prepare task-specific anatomy/pathology prior datasets from original MyoPS labels."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from nifti_io import copy_nifti, read_flat_data, write_flat_like


CHANNELS = {
    "scar": (("LGE", "LGE"),),
    "edema": (("LGE", "LGE"), ("T2", "T2"), ("C0", "bSSFP")),
}

DEFAULT_CENTERS = {
    "scar": None,
    "edema": ("CenterB", "CenterC"),
}


def sanitize_case_id(*parts: str) -> str:
    cleaned = []
    for part in parts:
        token = "".join(ch if ch.isalnum() else "_" for ch in part)
        token = "_".join(x for x in token.split("_") if x)
        if token:
            cleaned.append(token)
    return "MyoPS_" + "_".join(cleaned)


def case_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("Case*") if path.is_dir())


def modality_path(case_dir: Path, modality: str) -> Path:
    return case_dir / f"{case_dir.name}_{modality}.nii.gz"


def label_path(case_dir: Path) -> Path:
    return case_dir / f"{case_dir.name}_gd.nii.gz"


def load_label(path: Path) -> tuple[np.ndarray, dict]:
    flat, info = read_flat_data(path)
    data = flat
    slope = info["scl_slope"]
    intercept = info["scl_inter"]
    if slope not in (0, 1):
        data = data.astype(np.float64) * slope + intercept
    return np.rint(data).astype(np.int64, copy=False), info


def remap_prior_label(src: Path, dst: Path, task: str) -> dict:
    data, _ = load_label(src)
    labels = set(int(value) for value in np.unique(data))
    allowed = {0, 1, 200, 500, 600, 1220, 2221}
    unknown = sorted(labels.difference(allowed))
    if unknown:
        raise ValueError(f"Unexpected labels in {src}: {unknown}")

    out = np.zeros(data.shape, dtype=np.uint8)
    if task == "scar":
        myocardium = np.isin(data, [200, 1220])
        lesion = np.isin(data, [1, 2221])
    elif task == "edema":
        myocardium = np.isin(data, [1, 200, 2221])
        lesion = data == 1220
    else:
        raise ValueError(task)
    out[myocardium] = 1
    out[lesion] = 2
    write_flat_like(src, dst, out, dtype=np.uint8)
    return {
        "myocardium_voxels": int(np.count_nonzero(out == 1)),
        "lesion_voxels": int(np.count_nonzero(out == 2)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--task", choices=("scar", "edema"), required=True)
    parser.add_argument("--centers", nargs="*", default=None)
    parser.add_argument("--min-slices", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def slice_count(path: Path) -> int:
    _, info = read_flat_data(path)
    if len(info["shape"]) < 3:
        return 1
    return int(info["shape"][2])


def main() -> None:
    args = parse_args()
    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output dataset is not empty: {args.output_dir}")

    images_tr = args.output_dir / "imagesTr"
    labels_tr = args.output_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    centers = DEFAULT_CENTERS[args.task] if args.centers is None else tuple(args.centers)
    channels = CHANNELS[args.task]
    required_modalities = [modality for modality, _ in channels]

    records = []
    for case_dir in case_dirs(args.train_root):
        center = case_dir.parent.name
        if centers is not None and center not in centers:
            continue
        label = label_path(case_dir)
        if not label.is_file():
            continue
        modalities = {name: modality_path(case_dir, name) for name in required_modalities}
        if any(not path.is_file() for path in modalities.values()):
            continue
        if slice_count(modalities[required_modalities[0]]) < args.min_slices:
            continue

        case_id = sanitize_case_id(center, case_dir.name)
        for channel_index, (modality, _) in enumerate(channels):
            copy_nifti(
                modality_path(case_dir, modality),
                images_tr / f"{case_id}_{channel_index:04d}.nii.gz",
            )
        label_stats = remap_prior_label(label, labels_tr / f"{case_id}.nii.gz", args.task)
        records.append(
            {
                "case_id": case_id,
                "center": center,
                "source_case": str(case_dir),
                "label_stats": label_stats,
            }
        )
        print(f"Prepared {args.task} prior case: {case_id}")
        if args.max_cases is not None and len(records) >= args.max_cases:
            break

    if not records:
        raise RuntimeError(f"No training cases prepared from {args.train_root}")

    dataset_json = {
        "channel_names": {str(index): name for index, (_, name) in enumerate(channels)},
        "labels": {
            "background": 0,
            "myocardium_context": 1,
            f"{args.task}_target": 2,
        },
        "numTraining": len(records),
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "SimpleITKIO",
    }
    with open(args.output_dir / "dataset.json", "w", encoding="utf-8") as file:
        json.dump(dataset_json, file, indent=2)

    manifest = {
        "schema": "myops_anatomy_prior_v1",
        "dataset_id": args.dataset_id,
        "dataset_name": args.dataset_name,
        "task": args.task,
        "channels": [name for _, name in channels],
        "centers": centers,
        "num_training": len(records),
        "training_cases": records,
    }
    with open(args.output_dir / "myops_prior_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    lesion_cases = sum(1 for row in records if row["label_stats"]["lesion_voxels"] > 0)
    print(f"Done. Prior dataset: {args.output_dir}")
    print(f"Training cases: {len(records)}")
    print(f"Cases with target lesion voxels: {lesion_cases}")


if __name__ == "__main__":
    main()
