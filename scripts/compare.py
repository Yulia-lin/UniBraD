import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def compare(reference, candidate):
    if reference.suffix.lower() == ".png":
        with Image.open(reference) as left, Image.open(candidate) as right:
            return left.mode == right.mode and np.array_equal(np.asarray(left), np.asarray(right))
    if reference.suffix.lower() == ".npz":
        with np.load(reference, allow_pickle=False) as left, np.load(candidate, allow_pickle=False) as right:
            if set(left.files) != set(right.files):
                return False
            for key in left.files:
                a, b = left[key], right[key]
                if a.dtype != b.dtype or not np.array_equal(a, b):
                    return False
            return True
    raise ValueError(f"Expected a PNG or NPZ reference, received {reference}")


def main():
    parser = argparse.ArgumentParser(description="Compare a UniBraD output against a saved reference")
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if not compare(args.reference, args.candidate):
        raise SystemExit(f"Different outputs: {args.reference} and {args.candidate}")
    print(f"Exact match: {args.candidate}")


if __name__ == "__main__":
    main()
