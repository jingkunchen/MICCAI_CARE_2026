#!/usr/bin/env python3
"""Fail when staged or tracked files look unsafe for this CARE repository."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

BLOCKED_DIRECTORIES = {
    "checkpoints",
    "data",
    "datasets",
    "exports",
    "outputs",
    "patient_data",
    "patient_metadata",
    "predictions",
    "private",
    "raw_data",
    "sensitive",
    "submissions",
}
BLOCKED_SUFFIXES = (
    ".7z",
    ".db",
    ".dcm",
    ".dicom",
    ".feather",
    ".mat",
    ".mha",
    ".mhd",
    ".mnc",
    ".mnc.gz",
    ".nii",
    ".nii.gz",
    ".npy",
    ".npz",
    ".nrrd",
    ".parquet",
    ".sqlite",
    ".sqlite3",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".zip",
)
WEIGHT_SUFFIXES = (
    ".bin",
    ".ckpt",
    ".engine",
    ".h5",
    ".hdf5",
    ".onnx",
    ".pb",
    ".plan",
    ".pt",
    ".pth",
    ".safetensors",
    ".tflite",
)
OFFICIAL_TASKS = {
    ("left_atrium", "la_cavity_segmentation_mri"),
    ("left_atrium", "la_multistructure_segmentation_ct"),
    ("left_atrium", "la_scar_quantification_mri"),
    ("liver", "lifs"),
    ("liver", "liseg"),
    ("myocardium", "cinemyops"),
    ("myocardium", "myops"),
    ("whole_heart", "whole_heart_segmentation"),
}
SENSITIVE_NAMES = {
    ".env",
    ".netrc",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
}
SENSITIVE_SUFFIXES = (".key", ".p12", ".pem", ".pfx")
SUSPICIOUS_TABULAR_NAME = re.compile(
    r"(?:patient|subject|case[_-]?metadata).*(?:\.csv|\.json)$", re.IGNORECASE
)
SUSPICIOUS_JSON_NAME = re.compile(
    r"(?:credential|secret|service[_-]?account).*\.json$", re.IGNORECASE
)
SECRET_PATTERNS = {
    "GitHub token": re.compile(rb"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{20,}"),
    "private key": re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    "assigned secret": re.compile(
        rb"(?i)(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{16,}"
    ),
}
MAX_TEXT_SCAN_BYTES = 5 * 1024 * 1024
LARGE_FILE_BYTES = 50 * 1024 * 1024
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1\n"


def git(*arguments: str, text: bool = False) -> bytes | str:
    result = subprocess.run(
        ["git", *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
    )
    return result.stdout


def repository_paths(scan_all: bool) -> list[str]:
    if scan_all:
        output = git("ls-files", "-z")
    else:
        output = git(
            "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"
        )
    assert isinstance(output, bytes)
    return [item.decode("utf-8", "surrogateescape") for item in output.split(b"\0") if item]


def index_blob(path: str) -> bytes:
    output = git("show", f":{path}")
    assert isinstance(output, bytes)
    return output


def index_blob_size(path: str) -> int:
    output = git("cat-file", "-s", f":{path}", text=True)
    assert isinstance(output, str)
    return int(output.strip())


def uses_lfs(path: str) -> bool:
    output = git("check-attr", "--cached", "filter", "--", path, text=True)
    assert isinstance(output, str)
    return output.rstrip().endswith(": lfs")


def is_task_weight_path(path: PurePosixPath) -> bool:
    parts = tuple(part.lower() for part in path.parts)
    return (
        len(parts) >= 5
        and parts[0] == "tracks"
        and (parts[1], parts[2]) in OFFICIAL_TASKS
        and parts[3] == "weights"
    )


def path_errors(path: str) -> list[str]:
    normalized = path.lower()
    pure_path = PurePosixPath(path)
    errors: list[str] = []

    if normalized != "data/readme.md" and any(
        part.lower() in BLOCKED_DIRECTORIES for part in pure_path.parts
    ):
        errors.append("path is inside a blocked data/output directory")
    if normalized.endswith(BLOCKED_SUFFIXES):
        errors.append("file type is reserved for data, predictions, databases, or archives")
    basename = pure_path.name.lower()
    if (
        basename in SENSITIVE_NAMES
        or basename.startswith(".env.")
        or basename.endswith(SENSITIVE_SUFFIXES)
    ):
        errors.append("sensitive credential filename")
    if SUSPICIOUS_TABULAR_NAME.search(pure_path.name):
        errors.append("filename looks like patient- or subject-level metadata")
    if SUSPICIOUS_JSON_NAME.search(pure_path.name):
        errors.append("filename looks like credentials or secrets")

    if normalized.endswith(WEIGHT_SUFFIXES):
        if not is_task_weight_path(pure_path):
            errors.append(
                "model binary must be stored under tracks/<track>/<task>/weights/"
            )
        elif not uses_lfs(path):
            errors.append("model binary is not configured for Git LFS")
        elif not index_blob(path).startswith(LFS_POINTER_PREFIX):
            errors.append(
                "model binary is not an LFS pointer; install Git LFS before adding it"
            )
    return errors


def content_errors(path: str, size: int) -> list[str]:
    errors: list[str] = []
    if size > LARGE_FILE_BYTES and not uses_lfs(path):
        errors.append("file exceeds 50 MiB without Git LFS")
    if size > MAX_TEXT_SCAN_BYTES:
        return errors

    blob = index_blob(path)
    if b"\0" in blob:
        return errors
    for label, pattern in SECRET_PATTERNS.items():
        if pattern.search(blob):
            errors.append(f"content resembles a {label}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--staged", action="store_true", help="scan staged changes")
    scope.add_argument("--all", action="store_true", help="scan all files in the index")
    arguments = parser.parse_args()

    failures: list[tuple[str, str]] = []
    try:
        paths = repository_paths(arguments.all)
        for path in paths:
            for message in path_errors(path):
                failures.append((path, message))
            size = index_blob_size(path)
            for message in content_errors(path, size):
                failures.append((path, message))
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", "replace") if error.stderr else str(error)
        print(f"Safety scan could not run: {detail.strip()}", file=sys.stderr)
        return 2

    if failures:
        print("Repository safety scan failed:", file=sys.stderr)
        for path, message in failures:
            print(f"- {path}: {message}", file=sys.stderr)
        return 1

    print(f"Repository safety scan passed ({len(paths)} files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
