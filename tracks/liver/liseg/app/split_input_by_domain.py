#!/usr/bin/env python3
import argparse
import os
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
        vendor = next((part for part in path.parts if part.startswith("Vendor_")), "")
        cases.append((vendor, case, path))
    return cases


def is_ood(vendor: str, case: str) -> bool:
    vendor_norm = vendor.lower().replace("-", "_")
    case_norm = case.upper()
    return vendor_norm == "vendor_c" or case_norm.endswith("-C") or "VENDOR_C" in case_norm


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--id-dir", required=True, type=Path)
    parser.add_argument("--ood-dir", required=True, type=Path)
    args = parser.parse_args()

    for root in (args.id_dir, args.ood_dir):
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)

    id_count = 0
    ood_count = 0
    for vendor, case, src in find_cases(args.input_dir):
        domain = "ood" if is_ood(vendor, case) else "id"
        dst_root = args.ood_dir if domain == "ood" else args.id_dir
        vendor_dir = vendor if vendor else ("Vendor_C" if domain == "ood" else "Vendor_ID")
        dst = dst_root / vendor_dir / case / "GED4.nii.gz"
        link_or_copy(src, dst)
        if domain == "ood":
            ood_count += 1
        else:
            id_count += 1
        print(f"[split_input] {case}: vendor={vendor or 'NA'} -> {domain}")

    print(f"[split_input] id_cases={id_count} ood_cases={ood_count}")
    (args.id_dir / ".case_count").write_text(str(id_count), encoding="utf-8")
    (args.ood_dir / ".case_count").write_text(str(ood_count), encoding="utf-8")


if __name__ == "__main__":
    main()
