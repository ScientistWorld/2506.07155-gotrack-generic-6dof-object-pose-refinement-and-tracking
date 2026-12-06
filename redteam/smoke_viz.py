"""Smoke checks: generator timing, GT sanity statistics and example images."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from data import scene

OUT = Path("tmp/smoke")
OUT.mkdir(parents=True, exist_ok=True)


def flow_rgb(flow, vis):
    mag = np.linalg.norm(flow, axis=-1)
    ang = np.arctan2(flow[..., 1], flow[..., 0])
    hsv = np.zeros((*mag.shape, 3), dtype=np.uint8)
    hsv[..., 0] = ((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / 20.0 * 255, 0, 255).astype(np.uint8) * (vis > 0)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def main() -> None:
    t0 = time.time()
    pairs = [scene.make_training_pair(i) for i in range(12)]
    dt = (time.time() - t0) / 12
    stats = []
    rows = []
    for p in pairs:
        m = p["template_mask"].astype(bool)
        v = p["visibility"].astype(bool)
        fl = p["flow"].astype(np.float32)
        stats.append({"mask_px": int(m.sum()), "visible_frac": round(float(v.sum() / max(m.sum(), 1)), 3),
                      "flow_p50": round(float(np.median(np.linalg.norm(fl[v], axis=1))) if v.any() else -1, 2),
                      "flow_max": round(float(np.linalg.norm(fl[v], axis=1).max()) if v.any() else -1, 2)})
        vis_img = np.repeat((v * 255).astype(np.uint8)[..., None], 3, axis=2)
        rows.append(np.concatenate([p["template_rgb"], p["target_rgb"], vis_img, flow_rgb(fl, v)], axis=1))
    grid = np.concatenate(rows[:8], axis=0)
    cv2.imwrite(str(OUT / "train_pairs.png"), cv2.resize(grid[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print(json.dumps({"sec_per_training_pair": round(dt, 4), "pairs": stats}, indent=1))

    # GT flow check: warp template xyz through GT flow and compare with the observation xyz.
    obj = scene.prepare_object(scene.random_object(np.random.default_rng(5)))
    K = scene.intrinsics()
    rng = np.random.default_rng(9)
    gt = scene.sample_object_pose(rng)
    init = scene.perturb_pose(gt, rng, 20.0)
    tm = scene.render_template(obj, init, K)
    t1 = time.time()
    obs = scene.render_observation(obj, gt, K, rng)
    t_obs = time.time() - t1
    t1 = time.time()
    for _ in range(10):
        scene.render_template(obj, gt, K)
    t_tmpl = (time.time() - t1) / 10
    flow, vis = scene.correspondence_gt(tm, gt, K, obs)
    ys, xs = np.nonzero(vis > 0)
    u = np.rint(xs + flow[ys, xs, 0]).astype(int)
    v = np.rint(ys + flow[ys, xs, 1]).astype(int)
    err = np.linalg.norm(obs.xyz[v, u] - tm["xyz"][ys, xs], axis=1)
    print(json.dumps({"sec_render_observation": round(t_obs, 4), "sec_render_template": round(t_tmpl, 4),
                      "gt_xyz_err_median": float(np.median(err)), "gt_xyz_err_max": float(err.max()),
                      "visible": int(len(xs)), "template_px": int(tm["mask"].sum()), "occl": obs.occlusion_fraction}))

    # Validation examples: observation | template at coarse pose | template at GT pose.
    with np.load("data/val.npz") as z:
        d = {k: np.array(z[k]) for k in z.files}
    objs = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
    rows = []
    for i in range(8):
        o = objs[int(d["ref_object"][i])]
        a = scene.render_template(o, d["ref_init_pose"][i], d["K"])["rgb"]
        b = scene.render_template(o, d["ref_gt_pose"][i], d["K"])["rgb"]
        rows.append(np.concatenate([d["ref_target_rgb"][i], (a * 255).astype(np.uint8), (b * 255).astype(np.uint8)], axis=1))
    cv2.imwrite(str(OUT / "val_examples.png"), cv2.resize(np.concatenate(rows, 0)[..., ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    init_err = [scene.rotation_angle_deg(d["ref_init_pose"][i][:3, :3], d["ref_gt_pose"][i][:3, :3]) for i in range(len(d["ref_gt_pose"]))]
    print(json.dumps({"val_ref_init_rot_err_mean": float(np.mean(init_err)), "val_occlusion_mean": float(d["ref_occlusion"].mean()),
                      "val_occluded_frac": float((d["ref_occlusion"] > 0.05).mean()), "diam_mean": float(d["diameters"].mean())}))


if __name__ == "__main__":
    main()
