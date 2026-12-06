"""Better-variant candidate: multi-start refinement selected by the paper's
pose-quality score (weighted inlier ratio). Refinement experiment: refine from
the coarse pose and from 4 copies rotated by 10 degrees about random axes; keep
the result with the highest quality. Multi-hypothesis experiment: unchanged
reference behaviour. Reads inference inputs only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import scene
from method.gotrack_compact import SPLITS, load_model, pick_device, refine, set_determinism


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--starts", type=int, default=4)
    args = p.parse_args()
    set_determinism(0)
    device = pick_device()
    model = load_model(args.checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        with np.load(SPLITS[split], allow_pickle=False) as z:
            d = {k: np.array(z[k]) for k in scene.INPUT_KEYS}
        K = d["K"]
        objects = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
        out = {"refinement": {}, "multi_hypothesis": {}}
        for i in range(len(d["ref_init_pose"])):
            obs = d["ref_target_rgb"][i].astype(np.float32) / 255.0
            obj = objects[int(d["ref_object"][i])]
            rng = np.random.default_rng([7, i])
            starts = [d["ref_init_pose"][i]] + [scene.perturb_pose(d["ref_init_pose"][i], rng, 10.0, (0, 0, 0)) for _ in range(args.starts)]
            res = [refine(model, obj, obs, s, K, device) for s in starts]
            out["refinement"][str(i)] = res[int(np.argmax([r[1] for r in res]))][0].tolist()
        for i in range(len(d["mh_init_poses"])):
            obs = d["mh_target_rgb"][i].astype(np.float32) / 255.0
            obj = objects[int(d["mh_object"][i])]
            res = [refine(model, obj, obs, h, K, device) for h in d["mh_init_poses"][i]]
            out["multi_hypothesis"][str(i)] = res[int(np.argmax([r[1] for r in res]))][0].tolist()
        path = args.out_dir / f"predictions_{split}.json"
        path.write_text(json.dumps(out))
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
