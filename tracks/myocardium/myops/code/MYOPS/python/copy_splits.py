#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    with open(args.source, encoding="utf-8") as file:
        splits = json.load(file)
    if not isinstance(splits, list) or not splits:
        raise ValueError(f"Invalid splits file: {args.source}")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source, args.target)
    print(f"Copied {len(splits)} leakage-safe folds: {args.source} -> {args.target}")


if __name__ == "__main__":
    main()
