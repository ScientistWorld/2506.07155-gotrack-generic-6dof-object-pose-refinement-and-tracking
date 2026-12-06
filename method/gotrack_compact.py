"""Compact GoTrack pose refiner (scaled reproduction of the paper's Sec. 3.1).

One refinement iteration:
  1. render an RGB-D template of the CAD model at the current pose estimate
     (online rendering, gray background, fixed lighting),
  2. a network predicts template->image optical flow and, for every template
     pixel, the likelihood that it is visible in the image,
  3. template pixels with visibility above tau_v are lifted to 3D object points
     through the template depth and intrinsics (2D-3D correspondences, weighted
     by visibility),
  4. EPnP inside RANSAC, then Levenberg-Marquardt on the inliers,
  5. pose quality q = sum of weights of inlier correspondences / sum of all
     weights (no scoring network).
The paper's pose-refinement setting runs 5 iterations. With several coarse
hypotheses, every hypothesis is refined and the one with the highest q is
returned.

Network (scaled stand-in for frozen DINOv2 + CroCo decoder + DPT head): a
shared dilated CNN encoder produces dense features for template and image;
all-pairs feature correlation inside a search window gives the flow
(soft-argmax for training, argmax + 3x3 soft-argmax at inference); a small
head predicts visibility from the template feature and its matching
statistics. Training uses the paper's loss (BCE on visibility plus a
visibility-weighted L1 flow loss, averaged over template-mask pixels) plus a
cross-entropy correspondence term on the correlation volume, which the
from-scratch compact encoder needs in place of pretrained DINOv2 features. The
training data are procedurally generated objects with heavy appearance
randomisation (lighting, clutter, occluders, blur, noise).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import scene

TAU_V = 0.3  # visibility threshold (paper)
TAU_R = 2.0  # RANSAC re-projection threshold in px (official GoTrack default)
RANSAC_ITERS = 400  # paper
RANSAC_CONF = 0.999
N_ITERS = 5  # paper's pose-refinement setting
WINDOW = 24  # flow search radius (px) on 96 px crops
MIN_CORR = 6

SPLITS = {"val": Path("data/val.npz"), "test": Path("data/test_inputs.npz")}


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def pick_device(force_cpu: bool = False) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------

class FlowVisibilityNet(nn.Module):
    def __init__(self, width: int = 64, feat_dim: int = 32, window: int = WINDOW):
        super().__init__()
        self.width = width
        self.feat_dim = feat_dim
        self.window = window

        def block(cin: int, cout: int, d: int = 1):
            return [nn.Conv2d(cin, cout, 3, padding=d, dilation=d), nn.GroupNorm(8, cout), nn.ReLU(inplace=True)]

        layers = (
            block(6, width) + block(width, width) + block(width, width, 2)
            + block(width, width, 4) + block(width, width, 8) + block(width, width)
        )
        layers.append(nn.Conv2d(width, feat_dim, 1))
        self.encoder = nn.Sequential(*layers)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.visibility_head = nn.Sequential(nn.Linear(feat_dim + 3, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def encode(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """rgb: B x 3 x H x W in [0,1]; mask: B x 1 x H x W -> B x D x H x W unit features."""
        B, _, H, W = rgb.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=rgb.device),
            torch.linspace(-1.0, 1.0, W, device=rgb.device),
            indexing="ij",
        )
        coords = torch.stack([xx, yy])[None].expand(B, -1, -1, -1)
        x = torch.cat([(rgb - 0.5) / 0.25, mask, coords], dim=1)
        return F.normalize(self.encoder(x), dim=1)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(1.0, 100.0)

    def correlate(self, f_src: torch.Tensor, f_tgt: torch.Tensor, src_xy: torch.Tensor, tgt_xy: torch.Tensor):
        """f_src: N x D, f_tgt: D x HW, src_xy: N x 2, tgt_xy: HW x 2."""
        sim = f_src @ f_tgt
        inwin = ((tgt_xy[None, :, 0] - src_xy[:, None, 0]).abs() <= self.window) & (
            (tgt_xy[None, :, 1] - src_xy[:, None, 1]).abs() <= self.window
        )
        logits = (sim * self.scale()).masked_fill(~inwin, -1e4)
        return sim, logits, inwin

    def visibility_logits(self, f_src, sim, logits, inwin) -> torch.Tensor:
        top2 = sim.masked_fill(~inwin, -2.0).topk(2, dim=1).values
        prob_max = torch.softmax(logits, dim=1).max(dim=1).values
        feats = torch.cat([f_src, top2[:, :1], top2[:, :1] - top2[:, 1:2], prob_max[:, None]], dim=1)
        return self.visibility_head(feats)[:, 0]


def pixel_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1).float()


def load_model(path: Path, device: torch.device) -> FlowVisibilityNet:
    ckpt = torch.load(path, map_location="cpu")
    model = FlowVisibilityNet(width=int(ckpt["width"]), feat_dim=int(ckpt["feat_dim"]), window=int(ckpt["window"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def _load_shard(path: Path, n_valid: int) -> dict:
    with np.load(path) as z:
        return {k: np.array(z[k][:n_valid]) for k in z.files}


def batch_loss(model, data: dict, idx: np.ndarray, rng: np.random.Generator, device, max_points: int) -> Optional[torch.Tensor]:
    tm_np = data["template_mask"][idx].astype(bool) & (data["template_depth"][idx] > 0)
    tr = torch.from_numpy(data["template_rgb"][idx]).to(device).permute(0, 3, 1, 2).float() / 255.0
    ob = torch.from_numpy(data["target_rgb"][idx]).to(device).permute(0, 3, 1, 2).float() / 255.0
    tm = torch.from_numpy(tm_np.astype(np.float32)).to(device)[:, None]
    f_t = model.encode(tr, tm)
    f_o = model.encode(ob, torch.zeros_like(tm))
    B, D, H, W = f_t.shape
    tgt_xy = pixel_grid(H, W, device)
    losses = []
    for b in range(B):
        ys, xs = np.nonzero(tm_np[b])
        if len(xs) < 16:
            continue
        if len(xs) > max_points:
            sel = rng.choice(len(xs), size=max_points, replace=False)
            ys, xs = ys[sel], xs[sel]
        ys_t = torch.from_numpy(ys).to(device)
        xs_t = torch.from_numpy(xs).to(device)
        src_xy = torch.stack([xs_t, ys_t], dim=1).float()
        fs = f_t[b][:, ys_t, xs_t].T
        ft = f_o[b].reshape(D, -1)
        sim, logits, inwin = model.correlate(fs, ft, src_xy, tgt_xy)
        pred_xy = torch.softmax(logits, dim=1) @ tgt_xy
        flow_pred = pred_xy - src_xy
        flow_gt = torch.from_numpy(data["flow"][idx[b]][ys, xs].astype(np.float32)).to(device)
        vis_gt = torch.from_numpy(data["visibility"][idx[b]][ys, xs].astype(np.float32)).to(device)
        vlog = model.visibility_logits(fs, sim, logits, inwin)
        # Paper loss: BCE on visibility + visibility-weighted L1 on the flow.
        per_px = F.binary_cross_entropy_with_logits(vlog, vis_gt, reduction="none") + vis_gt * 0.5 * (flow_pred - flow_gt).abs().sum(dim=1)
        # Correspondence term for the correlation layer (compact-scale stand-in
        # for the pretrained DINOv2 features the paper starts from): the
        # ground-truth target pixel of every visible template pixel is the
        # class of a softmax over the search window.
        end = torch.round(src_xy + flow_gt).long()
        ok = (vis_gt > 0.5) & (end[:, 0] >= 0) & (end[:, 0] < W) & (end[:, 1] >= 0) & (end[:, 1] < H)
        ok &= ((end[:, 0] - xs_t).abs() <= model.window) & ((end[:, 1] - ys_t).abs() <= model.window)
        loss_b = per_px.mean()
        if ok.any():
            loss_b = loss_b + F.cross_entropy(logits[ok], end[ok, 1] * W + end[ok, 0], reduction="sum") / len(per_px)
        losses.append(loss_b)
    if not losses:
        return None
    return torch.stack(losses).mean()


def train(args: argparse.Namespace) -> None:
    set_determinism(args.seed)
    device = pick_device(args.cpu)
    model = FlowVisibilityNet(width=args.width, feat_dim=args.feat_dim, window=args.window).to(device)
    n_shards = int(math.ceil(args.pairs / scene.SHARD_SIZE)) if args.pairs > 0 else 0
    shards = []
    for s in range(n_shards):
        path = scene.training_shard_path(args.cache_dir, s)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run `python -m data.make_training_cache --pairs {args.pairs}` first")
        shards.append((path, min(scene.SHARD_SIZE, args.pairs - s * scene.SHARD_SIZE)))
    steps_per_epoch = sum(int(math.ceil(n / args.batch)) for _, n in shards)
    total = max(1, steps_per_epoch * args.epochs)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    rng = np.random.default_rng(args.seed)
    step = 0
    t0 = time.time()
    running = []
    for epoch in range(args.epochs):
        for si in rng.permutation(len(shards)):
            path, n_valid = shards[si]
            data = _load_shard(path, n_valid)
            order = rng.permutation(n_valid)
            for b0 in range(0, n_valid, args.batch):
                loss = batch_loss(model, data, order[b0:b0 + args.batch], rng, device, args.max_points)
                if loss is None:
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                step += 1
                running.append(float(loss.detach()))
                if step % 200 == 0:
                    print(json.dumps({"epoch": epoch, "step": step, "of": total, "loss": float(np.mean(running)),
                                      "scale": float(model.scale().detach()), "sec": round(time.time() - t0, 1)}), flush=True)
                    running = []
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "width": args.width, "feat_dim": args.feat_dim, "window": args.window,
         "pairs": args.pairs, "epochs": args.epochs, "seed": args.seed, "steps": step},
        args.checkpoint,
    )
    print(json.dumps({"saved": str(args.checkpoint), "steps": step, "sec": round(time.time() - t0, 1)}), flush=True)


# ----------------------------------------------------------------------------
# Inference: flow -> 2D-3D -> PnP-RANSAC, iterated
# ----------------------------------------------------------------------------

@torch.no_grad()
def predict_flow(model: FlowVisibilityNet, tmpl_rgb: np.ndarray, tmpl_mask: np.ndarray, obs_rgb: np.ndarray, device, chunk: int = 2048):
    H, W = tmpl_mask.shape
    flow = np.zeros((H, W, 2), dtype=np.float32)
    vis = np.zeros((H, W), dtype=np.float32)
    ys, xs = np.nonzero(tmpl_mask)
    if len(xs) == 0:
        return flow, vis
    t = torch.from_numpy(np.ascontiguousarray(tmpl_rgb, dtype=np.float32)).to(device).permute(2, 0, 1)[None]
    o = torch.from_numpy(np.ascontiguousarray(obs_rgb, dtype=np.float32)).to(device).permute(2, 0, 1)[None]
    m = torch.from_numpy(tmpl_mask.astype(np.float32)).to(device)[None, None]
    f_t = model.encode(t, m)[0]
    f_o = model.encode(o, torch.zeros_like(m))[0]
    D = f_t.shape[0]
    ft = f_o.reshape(D, -1)
    tgt_xy = pixel_grid(H, W, device)
    off = torch.tensor([-1, 0, 1], device=device)
    dy, dx = torch.meshgrid(off, off, indexing="ij")
    dx, dy = dx.reshape(-1), dy.reshape(-1)
    for a in range(0, len(xs), chunk):
        ys_t = torch.from_numpy(ys[a:a + chunk]).to(device)
        xs_t = torch.from_numpy(xs[a:a + chunk]).to(device)
        src_xy = torch.stack([xs_t, ys_t], dim=1).float()
        fs = f_t[:, ys_t, xs_t].T
        sim, logits, inwin = model.correlate(fs, ft, src_xy, tgt_xy)
        best = logits.argmax(dim=1)
        bx, by = best % W, best // W
        nx = (bx[:, None] + dx[None]).clamp(0, W - 1)
        ny = (by[:, None] + dy[None]).clamp(0, H - 1)
        wts = torch.softmax(logits.gather(1, ny * W + nx), dim=1)
        tx = (wts * nx.float()).sum(1)
        ty = (wts * ny.float()).sum(1)
        v = torch.sigmoid(model.visibility_logits(fs, sim, logits, inwin))
        yy, xx = ys[a:a + chunk], xs[a:a + chunk]
        flow[yy, xx, 0] = (tx - xs_t.float()).cpu().numpy()
        flow[yy, xx, 1] = (ty - ys_t.float()).cpu().numpy()
        vis[yy, xx] = v.cpu().numpy()
    return flow, vis


def lift_template(depth: np.ndarray, K: np.ndarray, T_tmpl: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    z = depth[ys, xs].astype(np.float64)
    Pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=1)
    Tinv = np.linalg.inv(T_tmpl)
    return Pc @ Tinv[:3, :3].T + Tinv[:3, 3]


def project(P: np.ndarray, T: np.ndarray, K: np.ndarray) -> np.ndarray:
    Xc = P @ T[:3, :3].T + T[:3, 3]
    z = np.maximum(Xc[:, 2:3], 1e-9)
    return Xc[:, :2] / z * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def solve_pose(flow, vis, tmpl, T_tmpl, K, use_visibility: bool = True, use_ransac: bool = True):
    m = tmpl["mask"] & (tmpl["depth"] > 0)
    if use_visibility:
        m = m & (vis > TAU_V)
    ys, xs = np.nonzero(m)
    if len(xs) < MIN_CORR:
        return None
    pts3 = np.ascontiguousarray(lift_template(tmpl["depth"], K, T_tmpl, ys, xs), dtype=np.float64)
    pts2 = np.ascontiguousarray(np.stack([xs + flow[ys, xs, 0], ys + flow[ys, xs, 1]], axis=1), dtype=np.float64)
    w = vis[ys, xs].astype(np.float64) if use_visibility else np.ones(len(xs))
    Kd = np.asarray(K, dtype=np.float64)
    if use_ransac:
        cv2.setRNGSeed(0)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            pts3, pts2, Kd, None, iterationsCount=RANSAC_ITERS, reprojectionError=TAU_R,
            confidence=RANSAC_CONF, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inl is None or len(inl) < MIN_CORR:
            return None
        inl = inl[:, 0]
    else:
        ok, rvec, tvec = cv2.solvePnP(pts3, pts2, Kd, None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return None
        inl = np.arange(len(xs))
    rvec, tvec = cv2.solvePnPRefineLM(pts3[inl], pts2[inl], Kd, None, rvec, tvec)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.reshape(3)
    if not np.isfinite(T).all() or T[2, 3] <= 0.1:
        return None
    err = np.linalg.norm(project(pts3, T, Kd) - pts2, axis=1)
    quality = float(w[err <= TAU_R].sum() / max(w.sum(), 1e-12))
    return T, quality


def render_template_u8(obj, T, K):
    tmpl = scene.render_template(obj, T, K)
    tmpl["rgb"] = (np.clip(np.rint(tmpl["rgb"] * 255.0), 0, 255) / 255.0).astype(np.float32)
    return tmpl


def refine(model, obj, obs_rgb: np.ndarray, T0: np.ndarray, K: np.ndarray, device, iters: int = N_ITERS,
           use_visibility: bool = True, use_ransac: bool = True):
    T = np.array(T0, dtype=np.float64)
    quality = 0.0
    used = 0
    for _ in range(iters):
        tmpl = render_template_u8(obj, T, K)
        flow, vis = predict_flow(model, tmpl["rgb"], tmpl["mask"], obs_rgb, device)
        res = solve_pose(flow, vis, tmpl, T, K, use_visibility, use_ransac)
        if res is None:
            break
        T, quality = res
        used += 1
    return T, quality, used


def run_split(model, split_path: Path, device, iters: int, use_visibility: bool, use_ransac: bool, limit: int = 0) -> dict:
    with np.load(split_path, allow_pickle=False) as z:
        d = {k: np.array(z[k]) for k in scene.INPUT_KEYS}
    K = d["K"]
    objects = [scene.prepare_object(o) for o in json.loads(str(d["objects_json"]))]
    out = {"refinement": {}, "multi_hypothesis": {}, "info": {"refinement_quality": {}, "multi_hypothesis_quality": {}}}
    n_ref = len(d["ref_init_pose"]) if not limit else min(limit, len(d["ref_init_pose"]))
    n_mh = len(d["mh_init_poses"]) if not limit else min(limit, len(d["mh_init_poses"]))
    t0 = time.time()
    for i in range(n_ref):
        obs = d["ref_target_rgb"][i].astype(np.float32) / 255.0
        T, q, _ = refine(model, objects[int(d["ref_object"][i])], obs, d["ref_init_pose"][i], K, device, iters, use_visibility, use_ransac)
        out["refinement"][str(i)] = T.tolist()
        out["info"]["refinement_quality"][str(i)] = q
    for i in range(n_mh):
        obs = d["mh_target_rgb"][i].astype(np.float32) / 255.0
        obj = objects[int(d["mh_object"][i])]
        results = [refine(model, obj, obs, h, K, device, iters, use_visibility, use_ransac) for h in d["mh_init_poses"][i]]
        best = int(np.argmax([r[1] for r in results]))
        out["multi_hypothesis"][str(i)] = results[best][0].tolist()
        out["info"]["multi_hypothesis_quality"][str(i)] = [r[1] for r in results]
    print(json.dumps({"split": str(split_path), "refinement": n_ref, "multi_hypothesis": n_mh, "sec": round(time.time() - t0, 1)}), flush=True)
    return out


def predict(args: argparse.Namespace) -> None:
    set_determinism(0)
    device = pick_device(args.cpu)
    model = load_model(args.checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        out = run_split(model, SPLITS[split], device, args.iters, not args.no_visibility, not args.no_ransac, args.limit)
        path = args.out_dir / f"predictions_{split}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(out))
        os.replace(tmp, path)
        print(f"wrote {path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--pairs", type=int, default=16000)
    tr.add_argument("--epochs", type=int, default=6)
    tr.add_argument("--batch", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--width", type=int, default=64)
    tr.add_argument("--feat-dim", type=int, default=32)
    tr.add_argument("--window", type=int, default=WINDOW)
    tr.add_argument("--max-points", type=int, default=1024)
    tr.add_argument("--cache-dir", type=Path, default=Path("data/downloads/train_cache"))
    tr.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    tr.add_argument("--cpu", action="store_true")
    pr = sub.add_parser("predict")
    pr.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    pr.add_argument("--out-dir", type=Path, default=Path("method/outputs/gotrack_compact"))
    pr.add_argument("--splits", nargs="+", default=["val", "test"], choices=sorted(SPLITS))
    pr.add_argument("--iters", type=int, default=N_ITERS)
    pr.add_argument("--no-visibility", action="store_true")
    pr.add_argument("--no-ransac", action="store_true")
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
