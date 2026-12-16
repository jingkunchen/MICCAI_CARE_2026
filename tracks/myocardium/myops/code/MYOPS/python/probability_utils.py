from __future__ import annotations

from itertools import permutations
from pathlib import Path

import numpy as np

from nifti_io import read_flat_data


def load_nifti_xyz(path: Path) -> tuple[np.ndarray, dict]:
    flat, info = read_flat_data(path)
    return flat.reshape(info["shape"], order="F"), info


def load_probabilities_xyz(probability_path: Path, hard_path: Path) -> np.ndarray:
    with np.load(probability_path) as archive:
        if "probabilities" in archive:
            probabilities = archive["probabilities"]
        elif "softmax" in archive:
            probabilities = archive["softmax"]
        else:
            raise KeyError(
                f"{probability_path} has no probabilities/softmax key: {archive.files}"
            )
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 4:
        raise ValueError(f"Expected [C, *, *, *] probabilities, got {probabilities.shape}")

    hard_xyz, _ = load_nifti_xyz(hard_path)
    native_prediction = np.argmax(probabilities, axis=0)
    candidates = []
    for permutation in permutations(range(3)):
        candidate = np.transpose(native_prediction, permutation)
        if candidate.shape == hard_xyz.shape:
            agreement = float(np.mean(candidate == np.rint(hard_xyz)))
            candidates.append((agreement, permutation))
    if not candidates:
        raise ValueError(
            f"Cannot orient probabilities {probabilities.shape} to hard prediction "
            f"{hard_xyz.shape}: {probability_path}"
        )

    agreement, permutation = max(candidates, key=lambda item: item[0])
    if agreement < 0.999:
        raise RuntimeError(
            f"Probability/hard prediction agreement is only {agreement:.6f}: "
            f"{probability_path}"
        )
    axes = (0,) + tuple(index + 1 for index in permutation)
    return np.transpose(probabilities, axes)


def load_binary_foreground_probability(prediction_dir: Path, case_id: str) -> np.ndarray:
    hard = prediction_dir / f"{case_id}.nii.gz"
    probability = prediction_dir / f"{case_id}.npz"
    if not hard.is_file() or not probability.is_file():
        raise FileNotFoundError(f"Missing prediction pair for {case_id} in {prediction_dir}")
    probs = load_probabilities_xyz(probability, hard)
    if probs.shape[0] != 2:
        raise ValueError(f"Expected binary probabilities for {case_id}, got {probs.shape}")
    return probs[1]


def prior_channels_from_prediction(prediction_dir: Path, case_id: str) -> tuple[np.ndarray, np.ndarray]:
    hard = prediction_dir / f"{case_id}.nii.gz"
    probability = prediction_dir / f"{case_id}.npz"
    if not hard.is_file() or not probability.is_file():
        raise FileNotFoundError(f"Missing prior prediction pair for {case_id} in {prediction_dir}")
    probs = load_probabilities_xyz(probability, hard)
    if probs.shape[0] < 3:
        raise ValueError(f"Expected 3-class prior probabilities for {case_id}, got {probs.shape}")
    myocardium_prior = np.clip(probs[1] + probs[2], 0.0, 1.0).astype(np.float32)
    lesion_prior = np.clip(probs[2], 0.0, 1.0).astype(np.float32)
    return myocardium_prior, lesion_prior
