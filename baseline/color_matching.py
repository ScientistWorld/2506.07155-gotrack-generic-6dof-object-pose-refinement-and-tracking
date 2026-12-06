"""Hand-crafted baseline: raw-colour template matching + PnP-RANSAC.

No learning. Each refinement iteration renders the CAD template at the current
pose, matches every template pixel to the observed pixel with the closest RGB
value inside the same search window the learned refiner uses, keeps matches
whose colour distance is small, lifts them through the template depth and fits
the pose with EPnP-RANSAC + LM. Five iterations; with several coarse hypotheses
the one with the largest inlier ratio is returned.

Writes method/outputs/color_matching/predictions_{val,test}.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from data import scene

WINDOW = 24
MATCH_THRESHOLD = 0.08  # RGB distance (0-1 scale) for accepting a match
TAU_R = 2.0
ITERS = 5
SPLITS = {"val": Path("data/val.npz"), "test": Path("data/test_inputs.npz")}


def match_colors(tmpl_rgb: np.ndarray, mask: np.ndarray, obs: np.ndarray):
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    pad = np.pad(obs, ((WINDOW, WINDOW), (WINDOW, WINDOW), (0, 0)), constant_values=10.0)
    off = np.arange(-WINDOW, WINDOW + 1)
    dy, dx = np.meshgrid(off, off, indexing="ij")
    dy, dx = dy.reshape(-1), dx.reshape(-1)
    tx = np.zeros(len(xs))
    ty = np.zeros(len(xs))
    dist = np.zeros(len(xs))
    for a in range(0, len(xs), 256):
        y, x = ys[a:a + 256], xs[a:a + 256]
        cand = pad[y[:, None] + dy[None] + WINDOW, x[:, None] + dx[None] + WINDOW]  # n x C x 3
        d2 = ((cand - tmpl_rgb[y, x][:, None, :]) ** 2).sum(-1)
        best = d2.argmin(axis=1)
        tx[a:a + 256] = x + dx[best]
        ty[a:a + 256] = y + dy[best]
        dist[a:a + 256] = np.sqrt(d2[np.arange(len(y)), best])
    keep = dist < MATCH_THRESHOLD
    return ys[keep], xs[keep], tx[keep], ty[keep]


def solve(tmpl: dict, T: np.ndarray, K: np.ndarray, obs: np.ndarray):
    mask = tmpl["mask"] & (tmpl["depth"] > 0)
    ys, xs, tx, ty = match_colors(tmpl["rgb"], mask, obs)
    if len(xs) < 6:
        return None
    z = tmpl["depth"][ys, xs].astype(np.float64)
    Pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    Tinv = np.linalg.inv(T)
    pts3 = np.ascontiguousarray(Pc @ Tinv[:3, :3].T + Tinv[:3, 3])
    pts2 = np.ascontiguousarray(np.stack([tx, ty], axis=1).astype(np.float64))
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(pts3, pts2, K, None, iterationsCount=400, reprojectionError=TAU_R,
                                             confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(pts3[inl[:, 0]], pts2[inl[:, 0]], K, None, rvec, tvec)
    out = np.eye(4)
    out[:3, :3] = cv2.Rodrigues(rvec)[0]
    out[:3, 3] = tvec.reshape(3)
    if not np.isfinite(out).all() or out[2, 3] <= 0.1:
        return None
    return out, float(len(inl)) / max(int(mask.sum()), 1)


def refine(obj, obs: np.ndarray, T0: np.ndarray, K: np.ndarray):
    T = np.array(T0, dtype=np.float64)
    score = 0.0
    for _ in range(ITERS):
        tmpl = scene.render_template(obj, T, K)
        res = solve(tmpl, T, K, obs)
        if res is None:
            break
        T, score = res
    return T, score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("method/outputs/color_matching"))
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=sorted(SPLITS))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        with np.load(SPLITS[split], allow_pickle=False) as z:
            d = {k: np.array(z[k]) for k in scene.INPUT_KEYS}
        K = d["K"].astype(np.float64)
        objects = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
        out = {"refinement": {}, "multi_hypothesis": {}}
        for i in range(len(d["ref_init_pose"])):
            obs = d["ref_target_rgb"][i].astype(np.float64) / 255.0
            out["refinement"][str(i)] = refine(objects[int(d["ref_object"][i])], obs, d["ref_init_pose"][i], K)[0].tolist()
        for i in range(len(d["mh_init_poses"])):
            obs = d["mh_target_rgb"][i].astype(np.float64) / 255.0
            obj = objects[int(d["mh_object"][i])]
            res = [refine(obj, obs, h, K) for h in d["mh_init_poses"][i]]
            out["multi_hypothesis"][str(i)] = res[int(np.argmax([r[1] for r in res]))][0].tolist()
        path = args.out_dir / f"predictions_{split}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(out))
        os.replace(tmp, path)
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
