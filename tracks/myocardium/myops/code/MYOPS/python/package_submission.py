#!/usr/bin/env python3

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--team-name", default="Monster")
    args = parser.parse_args()

    files = sorted((args.prediction_dir / "MyoPS").rglob("*_pred.nii.gz"))
    if not files:
        raise FileNotFoundError(f"No predictions below {args.prediction_dir}")
    root_name = f"CARE-Myocardium-{args.team_name}"
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in files:
            relative = path.relative_to(args.prediction_dir)
            archive.write(path, Path(root_name) / relative)
    print(f"Packaged {len(files)} predictions: {args.zip_path}")


if __name__ == "__main__":
    main()
