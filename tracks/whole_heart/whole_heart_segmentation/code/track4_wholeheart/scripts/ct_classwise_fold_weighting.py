from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

try:
    from .postprocess_ct_aopa_soft import load_case_probability
    from .postprocess_predictions import load_sitk
except ImportError:
    from postprocess_ct_aopa_soft import load_case_probability
    from postprocess_predictions import load_sitk


CLASS_TO_LABEL = {
    "LV": 1,
    "RV": 2,
    "LA": 3,
    "RA": 4,
    "Myo": 5,
    "AO": 6,
    "PA": 7,
}
LABEL_TO_CLASS = {label: name for name, label in CLASS_TO_LABEL.items()}
FOLDS = [0, 1, 2, 3, 4]


def read_fold_scores(summary_csv: Path, run: str) -> dict[int, dict[int, float]]:
    scores: dict[int, dict[int, float]] = {label: {} for label in CLASS_TO_LABEL.values()}
    with summary_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("run") != run:
                continue
            class_name = row.get("class", "")
            if class_name not in CLASS_TO_LABEL:
                continue
            fold = int(float(row["fold"]))
            if fold not in FOLDS:
                continue
            scores[CLASS_TO_LABEL[class_name]][fold] = float(row["dsc"])
    missing = [
        f"{LABEL_TO_CLASS[label]}:fold{fold}"
        for label, by_fold in scores.items()
        for fold in FOLDS
        if fold not in by_fold
    ]
    if missing:
        raise ValueError(f"Missing class/fold scores in {summary_csv}: {missing}")
    return scores


def rank_weights(scores: dict[int, float], rank_values: list[float]) -> list[float]:
    if len(rank_values) != len(FOLDS):
        raise ValueError("rank_values must have 5 entries")
    ordered = sorted(FOLDS, key=lambda fold: (scores[fold], -fold), reverse=True)
    weights = {fold: rank_values[idx] for idx, fold in enumerate(ordered)}
    total = sum(weights.values())
    return [weights[fold] / total for fold in FOLDS]


def score_shrink_weights(scores: dict[int, float], alpha: float = 0.25) -> list[float]:
    values = np.asarray([scores[fold] for fold in FOLDS], dtype=np.float64)
    if float(values.max() - values.min()) < 1e-12:
        return [1.0 / len(FOLDS)] * len(FOLDS)
    centered = (values - values.mean()) / (values.std() + 1e-8)
    exp = np.exp(centered - centered.max())
    soft = exp / exp.sum()
    uniform = np.full_like(soft, 1.0 / len(FOLDS))
    mixed = (1.0 - alpha) * uniform + alpha * soft
    return [float(v) for v in mixed / mixed.sum()]


def candidate_from_scores(name: str, scores: dict[int, dict[int, float]], mode: str) -> dict[str, list[float]]:
    candidate: dict[str, list[float]] = {"0": [1.0 / len(FOLDS)] * len(FOLDS)}
    for label in CLASS_TO_LABEL.values():
        if mode == "rank-lite":
            weights = rank_weights(scores[label], [0.24, 0.22, 0.20, 0.18, 0.16])
        elif mode == "rank-strong":
            weights = rank_weights(scores[label], [0.30, 0.24, 0.20, 0.16, 0.10])
        elif mode == "score-shrink":
            weights = score_shrink_weights(scores[label], alpha=0.25)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        candidate[str(label)] = weights
    return candidate


def make_weights(args: argparse.Namespace) -> None:
    candidates: dict[str, dict[str, list[float]]] = {
        "uniform": {str(label): [1.0 / len(FOLDS)] * len(FOLDS) for label in range(8)}
    }
    for source in args.source:
        if "=" not in source:
            raise SystemExit("--source must be in name=/path/summary.csv format")
        source_name, csv_path = source.split("=", 1)
        source_name = source_name.strip()
        scores = read_fold_scores(Path(csv_path), args.run)
        for mode in args.mode:
            candidates[f"{source_name}_{mode}"] = candidate_from_scores(source_name, scores, mode)

    payload = {
        "folds": FOLDS,
        "run": args.run,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {args.output}")
    for name, weights in candidates.items():
        print(name)
        for label in range(1, 8):
            print(f"  {LABEL_TO_CLASS[label]}: {', '.join(f'{w:.3f}' for w in weights[str(label)])}")


def case_stem(case_name: str) -> str:
    return case_name[:-7] if case_name.endswith(".nii.gz") else Path(case_name).stem


def save_segmentation_like(reference_path: Path, segmentation: np.ndarray, output_path: Path) -> None:
    sitk = load_sitk()
    reference = sitk.ReadImage(str(reference_path))
    reference_shape = sitk.GetArrayFromImage(reference).shape
    if segmentation.shape != reference_shape:
        raise ValueError(f"Shape mismatch for {reference_path}: seg={segmentation.shape}, ref={reference_shape}")
    image = sitk.GetImageFromArray(segmentation.astype(np.uint8, copy=False))
    image.CopyInformation(reference)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(output_path))


def combine_case(args: argparse.Namespace) -> None:
    payload = json.loads(args.weights_json.read_text(encoding="utf-8"))
    candidates: dict[str, dict[str, list[float]]] = payload["candidates"]
    stem = case_stem(args.case_name)
    probabilities = []
    for fold in FOLDS:
        path = args.prob_root / f"fold_{fold}" / "validation" / f"{stem}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        probabilities.append(load_case_probability(path).astype(np.float32, copy=False))

    shape = probabilities[0].shape
    for fold, prob in zip(FOLDS, probabilities):
        if prob.shape != shape:
            raise ValueError(f"Probability shape mismatch for fold {fold}: {prob.shape} != {shape}")
    if len(shape) != 4:
        raise ValueError(f"Expected [C, Z, Y, X] probabilities, got {shape}")

    out_name = f"{stem}.nii.gz"
    for candidate_name, label_weights in candidates.items():
        combined = np.zeros(shape, dtype=np.float32)
        for label in range(shape[0]):
            weights = label_weights.get(str(label), [1.0 / len(FOLDS)] * len(FOLDS))
            if len(weights) != len(FOLDS):
                raise ValueError(f"{candidate_name} label {label} has {len(weights)} weights")
            for fold_idx, weight in enumerate(weights):
                combined[label] += probabilities[fold_idx][label] * float(weight)
        seg = np.argmax(combined, axis=0).astype(np.uint8)
        output_path = args.output_root / f"{candidate_name}_raw" / f"fold_{args.case_fold}" / "validation" / out_name
        save_segmentation_like(args.reference_image, seg, output_path)
        print(f"{candidate_name}: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CT class-wise fold weighting helpers.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make = subparsers.add_parser("make-weights")
    make.add_argument("--source", action="append", required=True, help="name=/path/to/summary.csv")
    make.add_argument("--run", default="stunet1000_legacy")
    make.add_argument("--mode", nargs="+", default=["rank-lite", "rank-strong", "score-shrink"])
    make.add_argument("--output", type=Path, required=True)
    make.set_defaults(func=make_weights)

    combine = subparsers.add_parser("combine-case")
    combine.add_argument("--case-name", required=True)
    combine.add_argument("--case-fold", type=int, required=True)
    combine.add_argument("--prob-root", type=Path, required=True)
    combine.add_argument("--reference-image", type=Path, required=True)
    combine.add_argument("--weights-json", type=Path, required=True)
    combine.add_argument("--output-root", type=Path, required=True)
    combine.set_defaults(func=combine_case)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
