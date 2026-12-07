"""Review probe: a simpler rule than the paper's pose-quality score for choosing among hypotheses.

Every hypothesis is refined exactly as the reference does (5 iterations, same network, visibility
and EPnP-RANSAC). The reference keeps the refined pose with the highest weighted inlier ratio; the
probe keeps the one whose rotation moved least during refinement (geodesic angle between the
hypothesis and its refined pose). The refinement experiment is the reference's, unchanged.
Both selections come from the same refined poses and are written as two entries:

    python -m redteam.review.vprobe_least_motion --checkpoint CKPT --out-quality DIR --out-probe DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import scene
from method.gotrack_compact import SPLITS, load_model, pick_device, refine, set_determinism


def rot_angle(ta, tb) -> float:
    r = np.asarray(ta)[:3, :3].T @ np.asarray(tb)[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-quality", type=Path, required=True)
    p.add_argument("--out-probe", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    args = p.parse_args()
    set_determinism(0)
    device = pick_device()
    model = load_model(args.checkpoint, device)
    for d_out in (args.out_quality, args.out_probe):
        d_out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        with np.load(SPLITS[split], allow_pickle=False) as z:
            d = {k: np.array(z[k]) for k in scene.INPUT_KEYS}
        K = d["K"]
        objects = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
        out_q = {"refinement": {}, "multi_hypothesis": {}}
        out_m = {"refinement": {}, "multi_hypothesis": {}}
        agree = 0
        for i in range(len(d["ref_init_pose"])):
            obs = d["ref_target_rgb"][i].astype(np.float32) / 255.0
            T, _, _ = refine(model, objects[int(d["ref_object"][i])], obs, d["ref_init_pose"][i], K, device)
            out_q["refinement"][str(i)] = out_m["refinement"][str(i)] = T.tolist()
        for i in range(len(d["mh_init_poses"])):
            obs = d["mh_target_rgb"][i].astype(np.float32) / 255.0
            obj = objects[int(d["mh_object"][i])]
            hyps = d["mh_init_poses"][i]
            res = [refine(model, obj, obs, h, K, device) for h in hyps]
            q_best = int(np.argmax([r[1] for r in res]))
            m_best = int(np.argmin([rot_angle(h, r[0]) for h, r in zip(hyps, res)]))
            agree += q_best == m_best
            out_q["multi_hypothesis"][str(i)] = res[q_best][0].tolist()
            out_m["multi_hypothesis"][str(i)] = res[m_best][0].tolist()
        for d_out, o in ((args.out_quality, out_q), (args.out_probe, out_m)):
            (d_out / f"predictions_{split}.json").write_text(json.dumps(o))
        print(json.dumps({"split": split, "multi_hypothesis": len(d["mh_init_poses"]), "same_choice": agree}), flush=True)


if __name__ == "__main__":
    main()
