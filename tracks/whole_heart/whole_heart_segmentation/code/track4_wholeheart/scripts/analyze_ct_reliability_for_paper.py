from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np


CLASSES = ["LV", "RV", "LA", "RA", "Myo", "AO", "PA"]
CLASS_TO_LABEL = {"LV": 1, "RV": 2, "LA": 3, "RA": 4, "Myo": 5, "AO": 6, "PA": 7}


def parse_named_paths(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"Expected name=/path format, got: {value}")
        name, path = value.split("=", 1)
        name = name.strip()
        if not name:
            raise SystemExit(f"Empty run name in: {value}")
        parsed[name] = Path(path)
    return parsed


def finite(values) -> list[float]:
    out = []
    for value in values:
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(value_f) and not math.isinf(value_f):
            out.append(value_f)
    return out


def finite_mean(values) -> float:
    values_f = finite(values)
    return mean(values_f) if values_f else math.nan


def finite_median(values) -> float:
    values_f = finite(values)
    return median(values_f) if values_f else math.nan


def read_metric_rows(path: Path, run_name: str | None = None) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"run", "fold", "case", "class", "dsc", "hd_mm", "assd_mm"}
    missing = required.difference(rows[0].keys()) if rows else required
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if run_name is not None:
        matched = [row for row in rows if row.get("run") == run_name]
        if matched:
            rows = matched
        else:
            for row in rows:
                row["run"] = run_name
    return rows


def summarize_classwise(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["run"], row["class"])].append(row)

    summary = []
    for (run, class_name), items in sorted(grouped.items()):
        summary.append(
            {
                "run": run,
                "class": class_name,
                "n": len(items),
                "dsc": finite_mean(item["dsc"] for item in items),
                "dsc_median": finite_median(item["dsc"] for item in items),
                "hd_mm": finite_mean(item["hd_mm"] for item in items),
                "assd_mm": finite_mean(item["assd_mm"] for item in items),
            }
        )
    return summary


def summarize_macro(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    classwise = summarize_classwise(rows)
    by_run: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in classwise:
        by_run[str(row["run"])].append(row)
    macro = []
    for run, items in sorted(by_run.items()):
        macro.append(
            {
                "run": run,
                "mean_dsc": finite_mean(item["dsc"] for item in items if item["class"] in CLASSES),
                "mean_hd_mm": finite_mean(item["hd_mm"] for item in items if item["class"] in CLASSES),
                "mean_assd_mm": finite_mean(item["assd_mm"] for item in items if item["class"] in CLASSES),
            }
        )
    return macro


def case_pair_deltas(
    rows: list[dict[str, str]],
    left_run: str,
    right_run: str,
) -> list[dict[str, object]]:
    keyed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        keyed[(row["run"], row["case"], row["class"])] = row

    out = []
    keys = {(case, class_name) for run, case, class_name in keyed if run == left_run}
    for case, class_name in sorted(keys):
        left = keyed.get((left_run, case, class_name))
        right = keyed.get((right_run, case, class_name))
        if left is None or right is None:
            continue
        out.append(
            {
                "case": case,
                "class": class_name,
                "dsc_delta": float(right["dsc"]) - float(left["dsc"]),
                "hd_delta_mm": float(right["hd_mm"]) - float(left["hd_mm"]),
                "assd_delta_mm": float(right["assd_mm"]) - float(left["assd_mm"]),
            }
        )
    return out


def routing_table(
    classwise: list[dict[str, object]],
    primary_run: str,
    donor_run: str,
    margin: float,
) -> list[dict[str, object]]:
    by_key = {(str(row["run"]), str(row["class"])): row for row in classwise}
    rows = []
    for class_name in CLASSES:
        primary = by_key.get((primary_run, class_name))
        donor = by_key.get((donor_run, class_name))
        if primary is None or donor is None:
            continue
        dsc_delta = float(donor["dsc"]) - float(primary["dsc"])
        assd_delta = float(donor["assd_mm"]) - float(primary["assd_mm"])
        hd_delta = float(donor["hd_mm"]) - float(primary["hd_mm"])
        use_donor = dsc_delta >= margin and assd_delta <= 0
        rows.append(
            {
                "class": class_name,
                "primary_dsc": primary["dsc"],
                "donor_dsc": donor["dsc"],
                "donor_minus_primary_dsc": dsc_delta,
                "donor_minus_primary_hd_mm": hd_delta,
                "donor_minus_primary_assd_mm": assd_delta,
                "routing_decision": "donor" if use_donor else "primary",
            }
        )
    return rows


def load_sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise SystemExit("SimpleITK is required for RA error analysis.") from exc
    return sitk


def find_gt_path(gt_dir: Path, pred_name: str) -> Path | None:
    candidates = [gt_dir / pred_name]
    if pred_name.endswith("_pred.nii.gz"):
        candidates.append(gt_dir / pred_name.replace("_pred.nii.gz", ".nii.gz"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def ra_error_profile(pred_dirs: dict[str, Path], gt_dir: Path, label: int) -> list[dict[str, object]]:
    sitk = load_sitk()
    rows = []
    for run, pred_dir in pred_dirs.items():
        for pred_path in sorted(pred_dir.rglob("*.nii.gz")):
            gt_path = find_gt_path(gt_dir, pred_path.name)
            if gt_path is None:
                continue
            pred_img = sitk.ReadImage(str(pred_path))
            gt_img = sitk.ReadImage(str(gt_path))
            pred = sitk.GetArrayFromImage(pred_img) == label
            gt = sitk.GetArrayFromImage(gt_img) == label
            if pred.shape != gt.shape:
                raise ValueError(f"Shape mismatch for {pred_path.name}: pred={pred.shape}, gt={gt.shape}")
            spacing = np.prod(pred_img.GetSpacing())
            tp = int(np.logical_and(pred, gt).sum())
            fp = int(np.logical_and(pred, ~gt).sum())
            fn = int(np.logical_and(~pred, gt).sum())
            pred_vox = int(pred.sum())
            gt_vox = int(gt.sum())
            rows.append(
                {
                    "run": run,
                    "case": pred_path.name,
                    "tp_vox": tp,
                    "fp_vox": fp,
                    "fn_vox": fn,
                    "pred_vox": pred_vox,
                    "gt_vox": gt_vox,
                    "fp_ml": fp * spacing / 1000.0,
                    "fn_ml": fn * spacing / 1000.0,
                    "pred_gt_volume_ratio": pred_vox / gt_vox if gt_vox else math.nan,
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value_f):
        return "nan"
    if math.isinf(value_f):
        return "inf"
    return f"{value_f:.4f}"


def write_md(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join(["---"] * len(fields)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field, "")) for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CT reliability-routing and paper ablation tables.")
    parser.add_argument("--case-csv", action="append", required=True, help="name=/path/case_metrics.csv")
    parser.add_argument("--primary-run", default=None)
    parser.add_argument("--donor-run", default=None)
    parser.add_argument("--final-run", default=None)
    parser.add_argument("--routing-margin", type=float, default=0.0005)
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--pred-dir", action="append", default=[], help="name=/path/predictions for RA error profile")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_rows: list[dict[str, str]] = []
    for name, path in parse_named_paths(args.case_csv).items():
        all_rows.extend(read_metric_rows(path, run_name=name))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    classwise = summarize_classwise(all_rows)
    macro = summarize_macro(all_rows)
    write_csv(args.output_dir / "ct_classwise_reliability.csv", classwise)
    write_md(args.output_dir / "ct_classwise_reliability.md", classwise)
    write_csv(args.output_dir / "ct_macro_ablation.csv", macro)
    write_md(args.output_dir / "ct_macro_ablation.md", macro)

    if args.primary_run and args.donor_run:
        routing = routing_table(classwise, args.primary_run, args.donor_run, args.routing_margin)
        write_csv(args.output_dir / "ct_reliability_routing.csv", routing)
        write_md(args.output_dir / "ct_reliability_routing.md", routing)

    if args.primary_run and args.final_run:
        deltas = case_pair_deltas(all_rows, args.primary_run, args.final_run)
        grouped = []
        for class_name in CLASSES:
            items = [row for row in deltas if row["class"] == class_name]
            if not items:
                continue
            grouped.append(
                {
                    "class": class_name,
                    "mean_dsc_delta": finite_mean(row["dsc_delta"] for row in items),
                    "median_dsc_delta": finite_median(row["dsc_delta"] for row in items),
                    "mean_hd_delta_mm": finite_mean(row["hd_delta_mm"] for row in items),
                    "mean_assd_delta_mm": finite_mean(row["assd_delta_mm"] for row in items),
                    "dsc_win_tie_loss": (
                        f"{sum(row['dsc_delta'] > 0 for row in items)}/"
                        f"{sum(abs(row['dsc_delta']) < 1e-12 for row in items)}/"
                        f"{sum(row['dsc_delta'] < 0 for row in items)}"
                    ),
                }
            )
        write_csv(args.output_dir / "ct_primary_to_final_case_delta_summary.csv", grouped)
        write_md(args.output_dir / "ct_primary_to_final_case_delta_summary.md", grouped)

    pred_dirs = parse_named_paths(args.pred_dir)
    if pred_dirs and args.gt_dir:
        ra_rows = ra_error_profile(pred_dirs, args.gt_dir, CLASS_TO_LABEL["RA"])
        write_csv(args.output_dir / "ct_ra_error_profile.csv", ra_rows)
        by_run = []
        grouped_ra: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in ra_rows:
            grouped_ra[str(row["run"])].append(row)
        for run, items in sorted(grouped_ra.items()):
            by_run.append(
                {
                    "run": run,
                    "n": len(items),
                    "mean_fp_ml": finite_mean(row["fp_ml"] for row in items),
                    "mean_fn_ml": finite_mean(row["fn_ml"] for row in items),
                    "mean_pred_gt_volume_ratio": finite_mean(row["pred_gt_volume_ratio"] for row in items),
                }
            )
        write_csv(args.output_dir / "ct_ra_error_profile_summary.csv", by_run)
        write_md(args.output_dir / "ct_ra_error_profile_summary.md", by_run)

    print(f"Wrote CT paper analysis tables to {args.output_dir}")


if __name__ == "__main__":
    main()
