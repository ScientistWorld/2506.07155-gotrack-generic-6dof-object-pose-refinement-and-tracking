"""Diagnostics: AR on the first n validation instances for any prediction files
(missing ids skipped). Uses the train-slice scorer's metric code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.train.evaluate import accuracy, load_answers


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--val", type=Path, default=Path("data/val.npz"))
    args = p.parse_args()
    ans = load_answers(args.val)
    n = args.n
    rows = {"coarse_pose": ([np.asarray(x) for x in ans["ref_init_pose"][:n]], [np.asarray(h[0]) for h in ans["mh_init_poses"][:n]])}
    for f in args.files:
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        ref = d.get("refinement", {})
        mh = d.get("multi_hypothesis", {})
        if not all(str(i) in ref for i in range(n)) or not all(str(i) in mh for i in range(n)):
            print(f"{f}: incomplete for n={n}")
            continue
        rows[str(f)] = ([np.asarray(ref[str(i)]) for i in range(n)], [np.asarray(mh[str(i)]) for i in range(n)])
    for name, (ref, mh) in rows.items():
        _, mspd, _, a1, a2 = accuracy(ref, ans["ref_gt_pose"][:n], ans["ref_object"][:n], ans)
        _, _, _, b1, b2 = accuracy(mh, ans["mh_gt_pose"][:n], ans["mh_object"][:n], ans)
        print(json.dumps({"name": name, "ref_ar": round((a1 + a2) / 2, 2), "ref_ar_mspd": round(a2, 2), "ref_ar_mssd": round(a1, 2),
                          "ref_median_mspd": round(float(np.median(mspd)), 2), "mh_ar": round((b1 + b2) / 2, 2)}))


if __name__ == "__main__":
    main()
