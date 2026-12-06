"""Paired comparison on the hidden test: per-instance AR (mean of the MSSD and
MSPD recall curves) for two methods on identical inputs, mean difference and a
95% bootstrap interval (2000 resamples, fixed seed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.test.evaluate import MSPD_THRESHOLDS_PX, MSSD_THRESHOLDS_REL, load_answers, pose_errors


def per_instance(path: Path, ans: dict) -> dict:
    d = json.loads(path.read_text())
    out = {}
    for exp, gt_key, obj_key in (("refinement", "ref_gt_pose", "ref_object"), ("multi_hypothesis", "mh_gt_pose", "mh_object")):
        vals = []
        for i in range(len(ans[gt_key])):
            ob = int(ans[obj_key][i])
            mssd, mspd = pose_errors(np.asarray(d[exp][str(i)], dtype=np.float64), ans[gt_key][i], ans["model_points"][ob], ans["K"])
            r1 = (mssd < MSSD_THRESHOLDS_REL * ans["diameters"][ob]).mean()
            r2 = (mspd < MSPD_THRESHOLDS_PX).mean()
            vals.append(100.0 * 0.5 * (r1 + r2))
        out[exp] = np.asarray(vals)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", type=Path, required=True)
    p.add_argument("--ref", default="gotrack_compact")
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--save", type=Path, default=None)
    args = p.parse_args()
    ans = load_answers()
    cache = {}
    rng = np.random.default_rng(0)
    rows = []
    for spec in args.pairs:
        a, b = spec.split(":") if ":" in spec else (spec, args.ref)
        for m in (a, b):
            if m not in cache:
                cache[m] = per_instance(args.outputs / m / "predictions_test.json", ans)
        for exp in ("refinement", "multi_hypothesis"):
            diff = cache[a][exp] - cache[b][exp]
            boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
            row = {"a": a, "b": b, "experiment": exp, "mean_diff_ar": round(float(diff.mean()), 2),
                   "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
                   "a_better": int((diff > 0).sum()), "b_better": int((diff < 0).sum())}
            rows.append(row)
            print(json.dumps(row))
    if args.save:
        args.save.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
