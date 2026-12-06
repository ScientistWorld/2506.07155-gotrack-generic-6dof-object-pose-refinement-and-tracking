"""Brute force the paper's refiner exists to avoid: render-and-compare search.

For every coarse pose, a cross-entropy search over 6D pose offsets (rotation
about the object centre + translation) renders the CAD template with the
public renderer and scores it by masked normalised cross-correlation with the
observed image (per channel, so global gain/offset changes cost nothing).
No learning, no flow. Multi-hypothesis: search from every hypothesis, keep the
best score. Reads inference inputs only.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from data import scene

POP, ELITE, ROUNDS = 40, 8, 15
SD0 = np.array([0.25, 0.25, 0.25, 0.03, 0.03, 0.10])
SD_MIN = np.array([2e-3, 2e-3, 2e-3, 5e-4, 5e-4, 1e-3])
SPLITS = {"val": Path("data/val.npz"), "test": Path("data/test_inputs.npz")}
_G = {}


def compose(x: np.ndarray, T0: np.ndarray) -> np.ndarray:
    T = np.array(T0, dtype=np.float64, copy=True)
    T[:3, :3] = scene.rodrigues(x[:3]) @ T0[:3, :3]
    T[:3, 3] = T0[:3, 3] + x[3:]
    return T


def loss(obj, T, K, obs) -> float:
    t = scene.render_template(obj, T, K)
    m = t["mask"]
    if m.sum() < 30:
        return 2.0
    a = t["rgb"][m].astype(np.float64)
    b = obs[m]
    a = a - a.mean(0)
    b = b - b.mean(0)
    ncc = (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-9)
    return float(1.0 - ncc.mean())


def search(obj, obs, T0, K, rng, rounds=ROUNDS):
    mu = np.zeros(6)
    sd = SD0.copy()
    best_x, best_f = np.zeros(6), loss(obj, T0, K, obs)
    for _ in range(rounds):
        X = mu + sd * rng.standard_normal((POP, 6))
        X[0], X[1] = mu, best_x
        f = np.array([loss(obj, compose(x, T0), K, obs) for x in X])
        order = np.argsort(f)
        if f[order[0]] < best_f:
            best_f, best_x = float(f[order[0]]), X[order[0]].copy()
        elite = X[order[:ELITE]]
        mu = elite.mean(0)
        sd = np.maximum(0.7 * elite.std(0) + 0.3 * sd, SD_MIN)
    return compose(best_x, T0), best_f


def _job(task):
    kind, i = task
    d, objects, K = _G["d"], _G["objects"], _G["K"]
    rng = np.random.default_rng(i)
    if kind == "ref":
        obs = d["ref_target_rgb"][i].astype(np.float64) / 255.0
        T, _ = search(objects[int(d["ref_object"][i])], obs, d["ref_init_pose"][i], K, rng)
        return kind, i, T.tolist()
    obs = d["mh_target_rgb"][i].astype(np.float64) / 255.0
    obj = objects[int(d["mh_object"][i])]
    res = [search(obj, obs, h, K, rng, rounds=10) for h in d["mh_init_poses"][i]]
    return kind, i, min(res, key=lambda r: r[1])[0].tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["test"], choices=sorted(SPLITS))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        with np.load(SPLITS[split], allow_pickle=False) as z:
            d = {k: np.array(z[k]) for k in scene.INPUT_KEYS}
        _G["d"], _G["K"] = d, d["K"].astype(np.float64)
        _G["objects"] = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
        n_ref, n_mh = len(d["ref_init_pose"]), len(d["mh_init_poses"])
        if args.limit:
            n_ref, n_mh = min(n_ref, args.limit), min(n_mh, args.limit)
        tasks = [("ref", i) for i in range(n_ref)] + [("mh", i) for i in range(n_mh)]
        workers = args.workers or scene.available_cpus()
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_job, tasks, chunksize=4)
        out = {"refinement": {}, "multi_hypothesis": {}}
        for kind, i, T in res:
            out["refinement" if kind == "ref" else "multi_hypothesis"][str(i)] = T
        path = args.out_dir / f"predictions_{split}.json"
        path.write_text(json.dumps(out))
        print(f"wrote {path} ({n_ref} + {n_mh})", flush=True)


if __name__ == "__main__":
    main()
