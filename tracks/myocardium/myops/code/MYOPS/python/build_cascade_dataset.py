#!/usr/bin/env python3
"""Append predicted myocardium/pathology prior channels to Dataset538/539."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nifti_io import write_flat_like
from probability_utils import prior_channels_from_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-prior-dir", type=Path, required=True)
    parser.add_argument("--test-prior-dir", type=Path, required=True)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-cases", type=int, default=None)
    return parser.parse_args()


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def source_case_ids(source_dir: Path, folder_name: str, max_cases: int | None = None) -> list[str]:
    folder = source_dir / folder_name
    case_ids = sorted(path.name[: -len("_0000.nii.gz")] for path in folder.glob("*_0000.nii.gz"))
    if max_cases is not None:
        case_ids = case_ids[:max_cases]
    return case_ids


def copy_source_dataset(
    source_dir: Path,
    output_dir: Path,
    train_keep: set[str] | None,
    test_keep: set[str] | None,
) -> None:
    for folder_name in ("imagesTr", "labelsTr", "imagesTs"):
        source_folder = source_dir / folder_name
        if not source_folder.is_dir():
            continue
        for source in sorted(source_folder.glob("*.nii.gz")):
            if folder_name == "labelsTr":
                case_id = source.name[: -len(".nii.gz")]
                if train_keep is not None and case_id not in train_keep:
                    continue
            elif folder_name == "imagesTr":
                case_id = source.name.rsplit("_", 1)[0]
                if train_keep is not None and case_id not in train_keep:
                    continue
            elif folder_name == "imagesTs":
                case_id = source.name.rsplit("_", 1)[0]
                if test_keep is not None and case_id not in test_keep:
                    continue
            link_or_copy(source, output_dir / folder_name / source.name)
    for filename in (
        "Test_name_pred_mapping.json",
        "myops_conversion_manifest.json",
        "synthetic_generation_manifest.json",
    ):
        source = source_dir / filename
        if source.is_file():
            shutil.copy2(source, output_dir / filename)


def case_ids_from_images(folder: Path) -> list[str]:
    return sorted(path.name[: -len("_0000.nii.gz")] for path in folder.glob("*_0000.nii.gz"))


def add_prior_channels(
    case_id: str,
    images_dir: Path,
    prior_dir: Path,
    first_prior_channel: int,
) -> dict:
    reference = images_dir / f"{case_id}_0000.nii.gz"
    if not reference.is_file():
        raise FileNotFoundError(reference)
    myocardium_prior, lesion_prior = prior_channels_from_prediction(prior_dir, case_id)
    write_flat_like(
        reference,
        images_dir / f"{case_id}_{first_prior_channel:04d}.nii.gz",
        myocardium_prior.ravel(order="F"),
        dtype=np.float32,
    )
    write_flat_like(
        reference,
        images_dir / f"{case_id}_{first_prior_channel + 1:04d}.nii.gz",
        lesion_prior.ravel(order="F"),
        dtype=np.float32,
    )
    return {
        "case_id": case_id,
        "myocardium_prior_mean": float(np.mean(myocardium_prior)),
        "lesion_prior_mean": float(np.mean(lesion_prior)),
        "lesion_prior_max": float(np.max(lesion_prior)),
    }


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    if source_dir == output_dir:
        raise ValueError("Source and output datasets must differ")
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output dataset is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_keep = set(source_case_ids(source_dir, "imagesTr", args.max_cases)) if args.max_cases else None
    test_keep = set(source_case_ids(source_dir, "imagesTs", args.max_cases)) if args.max_cases else None
    copy_source_dataset(source_dir, output_dir, train_keep, test_keep)
    with open(source_dir / "dataset.json", encoding="utf-8") as file:
        dataset_json = json.load(file)

    channel_names = {str(key): value for key, value in dataset_json["channel_names"].items()}
    first_prior_channel = len(channel_names)
    channel_names[str(first_prior_channel)] = "noNorm"
    channel_names[str(first_prior_channel + 1)] = "noNorm"
    dataset_json["channel_names"] = channel_names
    dataset_json["name"] = output_dir.name
    if train_keep is not None:
        dataset_json["numTraining"] = len(train_keep)
    with open(output_dir / "dataset.json", "w", encoding="utf-8") as file:
        json.dump(dataset_json, file, indent=2)

    train_cases = case_ids_from_images(output_dir / "imagesTr")
    test_cases = case_ids_from_images(output_dir / "imagesTs")
    if not train_cases:
        raise RuntimeError(f"No training cases found in {output_dir / 'imagesTr'}")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        train_records = list(
            executor.map(
                lambda case_id: add_prior_channels(
                    case_id, output_dir / "imagesTr", args.train_prior_dir, first_prior_channel
                ),
                train_cases,
            )
        )
        test_records = list(
            executor.map(
                lambda case_id: add_prior_channels(
                    case_id, output_dir / "imagesTs", args.test_prior_dir, first_prior_channel
                ),
                test_cases,
            )
        )

    manifest = {
        "schema": "myops_anatomy_cascade_v1",
        "source_dataset": str(source_dir),
        "output_dataset": str(output_dir),
        "train_prior_dir": str(args.train_prior_dir),
        "test_prior_dir": str(args.test_prior_dir),
        "first_prior_channel": first_prior_channel,
        "prior_channels": ["myocardium_prior", "target_lesion_prior"],
        "training_cases": train_records,
        "test_cases": test_records,
    }
    with open(output_dir / "anatomy_cascade_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print(f"Built cascade dataset: {output_dir}")
    print(f"Base channels: {first_prior_channel}; total channels: {first_prior_channel + 2}")
    print(f"Training cases: {len(train_records)}, imagesTs cases: {len(test_records)}")


if __name__ == "__main__":
    main()
