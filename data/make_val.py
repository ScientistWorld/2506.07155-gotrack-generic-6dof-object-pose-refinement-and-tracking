"""Build the public validation split (inputs + ground truth) -> data/val.npz.

The validation split uses the same generator and difficulty as the hidden test
split but different, publicly seeded objects and scenes. It is the split that
scripts/evaluate_train.sh scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import scene

VAL_SEED = [31337, 2025]
VAL_OBJECTS = 50
VAL_REFINE = 250
VAL_MULTI = 100


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/val.npz"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.output.exists() and not args.force:
        print(f"{args.output} exists; skipping")
        return
    arrays = scene.make_split(VAL_SEED, VAL_OBJECTS, VAL_REFINE, VAL_MULTI)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"wrote {args.output}: {VAL_REFINE} refinement + {VAL_MULTI} multi-hypothesis instances")


if __name__ == "__main__":
    main()
