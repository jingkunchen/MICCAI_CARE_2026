#!/usr/bin/env python3
import os
import argparse
import json
import shutil
from pathlib import Path


def find_cases(input_dir: Path):
    paths = sorted(input_dir.glob("Vendor_*/*/GED4.nii.gz"))
    if not paths:
        paths = sorted(input_dir.rglob("GED4.nii.gz"))
    if not paths:
        raise RuntimeError(f"No GED4.nii.gz found under {input_dir}")
    seen = set()
    cases = []
    for path in paths:
        case = path.parent.name
        if case in seen:
            raise RuntimeError(f"Duplicate case id {case!r}; paths must have unique parent directory names")
        seen.add(case)
        cases.append((case, path))
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--images-ts", required=True, type=Path)
    parser.add_argument("--mapping-json", required=True, type=Path)
    args = parser.parse_args()

    args.images_ts.mkdir(parents=True, exist_ok=True)
    for old in args.images_ts.glob("*.nii.gz"):
        old.unlink()

    mapping = {}
    for idx, (case, src) in enumerate(find_cases(args.input_dir), start=1):
        nn_id = f"{os.environ.get('CARE26_NN_ID_PREFIX', 'CARE26TEST')}_{idx:04d}"
        image_name = f"{nn_id}_0000.nii.gz"
        pred_name = f"{nn_id}.nii.gz"
        shutil.copy2(src, args.images_ts / image_name)
        mapping[pred_name] = f"{case}/GED4_pred.nii.gz"
        print(f"[prepare_input] {case}: {src} -> {image_name}")

    args.mapping_json.parent.mkdir(parents=True, exist_ok=True)
    args.mapping_json.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"[prepare_input] wrote {len(mapping)} GED4 cases to {args.images_ts}")


if __name__ == "__main__":
    main()
