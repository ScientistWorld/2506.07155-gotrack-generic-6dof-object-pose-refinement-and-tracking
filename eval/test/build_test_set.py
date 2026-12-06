"""Build the hidden test split.

Writes
  * data/test_inputs.npz  - what a method may read: observed RGB images, camera
    intrinsics, coarse pose(s) and the object models (CAD specs).
  * eval/test/answers.npz - ground-truth poses plus the evaluation geometry
    (model points, diameters, intrinsics, coarse poses) used by the scorer.

The secret seed below is the only way to regenerate the answers, and it lives
only in eval/test/. Both files are committed; this script is kept so the split
can be rebuilt bit-for-bit on the same software stack.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import scene

SECRET_SEED = [3921403875, 2702264330, 2453638975, 3102605867]
TEST_OBJECTS = 100
TEST_REFINE = 500
TEST_MULTI = 1000

ANSWER_KEYS = ("K", "ref_gt_pose", "ref_init_pose", "ref_object", "ref_occlusion",
               "mh_gt_pose", "mh_init_poses", "mh_object", "mh_occlusion",
               "model_points", "diameters")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, default=Path("data/test_inputs.npz"))
    p.add_argument("--answers", type=Path, default=Path("eval/test/answers.npz"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.inputs.exists() and args.answers.exists() and not args.force:
        print("test split exists; skipping")
        return
    arrays = scene.make_split(SECRET_SEED, TEST_OBJECTS, TEST_REFINE, TEST_MULTI)
    args.inputs.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.inputs, **{k: arrays[k] for k in scene.INPUT_KEYS})
    np.savez_compressed(args.answers, **{k: arrays[k] for k in ANSWER_KEYS})
    print(f"wrote {args.inputs} and {args.answers}")


if __name__ == "__main__":
    main()
