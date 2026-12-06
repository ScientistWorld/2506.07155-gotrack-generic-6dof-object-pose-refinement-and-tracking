"""Shortcut check (hand-written rule on the multi-hypothesis inputs): pick the
hypothesis whose rotation has the smallest summed geodesic distance to the
other four (the medoid) without looking at the image, and refine only it with
the reference model. Refinement block copied from the reference predictions.
In the first redesigned split all five hypotheses were perturbations around
the ground truth, so the medoid was usually the best one."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import scene
from method.gotrack_compact import SPLITS, load_model, pick_device, refine, set_determinism


def medoid(hyps: np.ndarray) -> int:
    n = len(hyps)
    D = np.array([[scene.rotation_angle_deg(hyps[i][:3, :3], hyps[j][:3, :3]) for j in range(n)] for i in range(n)])
    return int(np.argmin(D.sum(axis=1)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    p.add_argument("--ref-dir", type=Path, default=Path("method/outputs/gotrack_compact"))
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    set_determinism(0)
    device = pick_device()
    model = load_model(args.checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        with np.load(SPLITS[split], allow_pickle=False) as z:
            d = {k: np.array(z[k]) for k in scene.INPUT_KEYS}
        objects = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
        ref = json.loads((args.ref_dir / f"predictions_{split}.json").read_text())
        out = {"refinement": ref["refinement"], "multi_hypothesis": {}}
        for i in range(len(d["mh_init_poses"])):
            h = d["mh_init_poses"][i]
            obs = d["mh_target_rgb"][i].astype(np.float32) / 255.0
            T, _, _ = refine(model, objects[int(d["mh_object"][i])], obs, h[medoid(h)], d["K"], device)
            out["multi_hypothesis"][str(i)] = T.tolist()
        (args.out_dir / f"predictions_{split}.json").write_text(json.dumps(out))
        print(f"wrote {args.out_dir}/predictions_{split}.json", flush=True)


if __name__ == "__main__":
    main()
