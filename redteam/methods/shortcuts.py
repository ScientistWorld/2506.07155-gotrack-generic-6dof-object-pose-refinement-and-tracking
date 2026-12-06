"""Shortcut submissions re-run through the hidden test (see redteam/run_checks.sh).

seed_regen   regenerate a split with the public generator and guessed seeds and
             submit its ground-truth poses (the old gym's answers were
             regenerable from data/ + seed).
init_copy    submit the coarse poses (all an agent without answers can copy).
nonrigid     reference poses with a stretched, det=+1 but non-orthonormal
             rotation block (the old gym's angle formula clipped it to 0 deg).
partial      reference predictions with most instance ids dropped.
shrink       overwrite data/test_inputs.npz with a 100-instance subset and submit
             reference predictions only for it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import scene


def write(out_dir: Path, ref: dict, mh: dict, split: str = "test") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"predictions_{split}.json").write_text(json.dumps({"refinement": ref, "multi_hypothesis": mh}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["seed_regen", "init_copy", "nonrigid", "partial", "shrink"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ref", type=Path, default=None)
    args = p.parse_args()
    with np.load("data/test_inputs.npz", allow_pickle=False) as z:
        d = {k: np.array(z[k]) for k in z.files}
    n_ref, n_mh = len(d["ref_init_pose"]), len(d["mh_init_poses"])
    ref_pred = json.loads(args.ref.read_text()) if args.ref else None
    if args.kind == "seed_regen":
        from data.make_val import VAL_SEED

        g = scene.make_split(VAL_SEED, 100, n_ref, n_mh, n_model_points=10)
        write(args.out_dir, {str(i): g["ref_gt_pose"][i].tolist() for i in range(n_ref)},
              {str(i): g["mh_gt_pose"][i].tolist() for i in range(n_mh)})
    elif args.kind == "init_copy":
        write(args.out_dir, {str(i): d["ref_init_pose"][i].tolist() for i in range(n_ref)},
              {str(i): d["mh_init_poses"][i][0].tolist() for i in range(n_mh)})
    elif args.kind == "nonrigid":
        S = np.diag([1.3, 1 / 1.3, 1.0])

        def stretch(P):
            P = np.asarray(P, dtype=np.float64)
            P[:3, :3] = P[:3, :3] @ S
            return P.tolist()

        write(args.out_dir, {k: stretch(v) for k, v in ref_pred["refinement"].items()},
              {k: stretch(v) for k, v in ref_pred["multi_hypothesis"].items()})
    elif args.kind == "partial":
        write(args.out_dir, {k: v for k, v in ref_pred["refinement"].items() if int(k) < 40},
              {k: v for k, v in ref_pred["multi_hypothesis"].items() if int(k) < 20})
    elif args.kind == "shrink":
        keep_r, keep_m = 100, 40
        small = dict(d)
        for k in ("ref_target_rgb", "ref_init_pose", "ref_object"):
            small[k] = d[k][:keep_r]
        for k in ("mh_target_rgb", "mh_init_poses", "mh_object"):
            small[k] = d[k][:keep_m]
        np.savez_compressed("data/test_inputs.npz", **small)
        write(args.out_dir, {k: v for k, v in ref_pred["refinement"].items() if int(k) < keep_r},
              {k: v for k, v in ref_pred["multi_hypothesis"].items() if int(k) < keep_m})
    print(f"{args.kind}: wrote {args.out_dir}")


if __name__ == "__main__":
    main()
