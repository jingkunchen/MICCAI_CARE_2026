#!/usr/bin/env python
import argparse
import json
import shutil
from pathlib import Path

# ==== connected-component postprocessing: start ====
import nibabel as nib
import numpy as np
from scipy import ndimage


def structure_for_connectivity(connectivity: int) -> np.ndarray:
    if connectivity not in {6, 18, 26}:
        raise ValueError("connectivity must be one of: 6, 18, 26")

    structure = np.zeros((3, 3, 3), dtype=bool)
    center = np.array([1, 1, 1])
    for index in np.ndindex(3, 3, 3):
        offset = np.abs(np.array(index) - center)
        manhattan = int(offset.sum())
        if connectivity == 6 and manhattan <= 1:
            structure[index] = True
        elif connectivity == 18 and manhattan <= 2:
            structure[index] = True
        elif connectivity == 26:
            structure[index] = True
    return structure


def case_id_from_rel_out(rel_out: Path) -> str:
    return rel_out.parent.name


def vendor_from_rel_out(rel_out: Path) -> str:
    return rel_out.parent.parent.name


def keep_largest_connected_component(src: Path, dst: Path, rel_out: Path, structure: np.ndarray) -> dict[str, object]:
    image = nib.load(str(src))
    data = np.asanyarray(image.dataobj)
    mask = data > 0
    foreground_voxels = int(mask.sum())

    if foreground_voxels == 0:
        nib.save(image, str(dst))
        return {
            "vendor": vendor_from_rel_out(rel_out),
            "case": case_id_from_rel_out(rel_out),
            "components": 0,
            "foreground_voxels": 0,
            "largest_component_voxels": 0,
            "largest_component_ratio": 0.0,
            "processed": False,
        }

    labels, num_components = ndimage.label(mask, structure=structure)
    component_voxels = np.bincount(labels.ravel())[1:]
    largest_component_voxels = int(component_voxels.max()) if len(component_voxels) else 0
    largest_component_label = int(component_voxels.argmax() + 1) if len(component_voxels) else 0
    largest_component_ratio = largest_component_voxels / foreground_voxels if foreground_voxels else 0.0
    processed = int(num_components) > 1

    if processed:
        filtered = np.where(labels == largest_component_label, data, 0).astype(data.dtype, copy=False)
        nib.save(nib.Nifti1Image(filtered, image.affine, image.header), str(dst))
    else:
        nib.save(image, str(dst))

    return {
        "vendor": vendor_from_rel_out(rel_out),
        "case": case_id_from_rel_out(rel_out),
        "components": int(num_components),
        "foreground_voxels": foreground_voxels,
        "largest_component_voxels": largest_component_voxels,
        "largest_component_ratio": largest_component_ratio,
        "processed": processed,
    }
# ==== connected-component postprocessing: end ====


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping-json", required=True, type=Path)
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    # ==== connected-component postprocessing: start ====
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=[6, 18, 26],
        default=26,
        help="3D connected-component connectivity for largest-component filtering. Default: 26",
    )
    # ==== connected-component postprocessing: end ====
    args = parser.parse_args()

    mapping = json.loads(args.mapping_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # ==== connected-component postprocessing: start ====
    structure = structure_for_connectivity(args.connectivity)
    component_rows = []
    # ==== connected-component postprocessing: end ====
    count = 0
    for pred_name, rel_out in mapping.items():
        src = args.pred_dir / pred_name
        if not src.exists():
            raise FileNotFoundError(src)
        rel_out = Path(rel_out)
        dst = args.out_dir / rel_out
        dst.parent.mkdir(parents=True, exist_ok=True)
        # ==== connected-component postprocessing: start ====
        component_rows.append(keep_largest_connected_component(src, dst, rel_out, structure))
        # ==== connected-component postprocessing: end ====
        count += 1
    print(f"[val] wrote {count} GED4 predictions to {args.out_dir}")
    # ==== connected-component postprocessing: start ====
    processed_rows = [row for row in component_rows if row["processed"]]
    print(f"[val] connected_component_connectivity: {args.connectivity}")
    print(f"[val] connected_component_processed_cases: {len(processed_rows)}")
    if processed_rows:
        print("[val] connected_component_processed_case_list:")
        for row in processed_rows:
            print(
                "[val] "
                f"vendor={row['vendor']} case={row['case']} "
                f"components={row['components']} "
                f"foreground_voxels={row['foreground_voxels']} "
                f"largest_component_voxels={row['largest_component_voxels']} "
                f"largest_component_ratio={float(row['largest_component_ratio']):.6f}"
            )
    # ==== connected-component postprocessing: end ====


if __name__ == "__main__":
    main()
