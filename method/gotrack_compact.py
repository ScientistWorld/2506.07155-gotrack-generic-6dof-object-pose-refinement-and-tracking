"""Compact GoTrack-style flow refinement.

This scaled implementation preserves the paper's core computation: predict
template-to-frame flow and visibility, lift visible template pixels through
depth to 2D-3D correspondences, and fit a 6DoF pose with PnP-RANSAC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data.synthetic_pose import CuboidRenderer, RenderConfig, save_npz_dataset


class PairDataset(Dataset):
    def __init__(self, path: Path):
        self.data = np.load(path)

    def __len__(self) -> int:
        return int(self.data["target_rgb"].shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = np.concatenate(
            [
                self.data["template_rgb"][idx].transpose(2, 0, 1),
                self.data["target_rgb"][idx].transpose(2, 0, 1),
                self.data["template_depth"][idx][None] / 3.5,
                self.data["template_mask"][idx][None],
            ],
            axis=0,
        ).astype(np.float32)
        return {
            "x": torch.from_numpy(x),
            "flow": torch.from_numpy(self.data["flow"][idx].transpose(2, 0, 1).astype(np.float32)),
            "visibility": torch.from_numpy(self.data["visibility"][idx][None].astype(np.float32)),
            "mask": torch.from_numpy(self.data["template_mask"][idx][None].astype(np.float32)),
        }


class FlowVisibilityNet(nn.Module):
    def __init__(self, in_channels: int = 8, width: int = 40):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(width * 4, width * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(width * 2, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, 3, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.dec(self.enc(x))
        return y[:, :2], y[:, 2:3]


def train(args: argparse.Namespace) -> None:
    cfg = RenderConfig(image_size=args.image_size, points_per_axis=args.points_per_axis)
    if not args.train_data.exists():
        save_npz_dataset(args.train_data, args.train_samples, cfg, seed=11)
    if not args.test_data.exists():
        save_npz_dataset(args.test_data, args.test_samples, cfg, seed=29)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = FlowVisibilityNet(width=args.width).to(device)
    loader = DataLoader(PairDataset(args.train_data), batch_size=args.batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            x = batch["x"].to(device)
            flow_gt = batch["flow"].to(device)
            vis_gt = batch["visibility"].to(device)
            mask = batch["mask"].to(device)
            flow, vis_logits = model(x)
            flow_loss = (torch.abs(flow - flow_gt) * vis_gt).sum() / (vis_gt.sum() * 2.0 + 1e-6)
            vis_loss = (bce(vis_logits, vis_gt) * mask).sum() / (mask.sum() + 1e-6)
            loss = flow_loss + vis_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        print(json.dumps({"epoch": epoch + 1, "loss": float(np.mean(losses))}), flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "width": args.width}, args.checkpoint)


def _pose_errors(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    dR = pred[:3, :3] @ gt[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    trans = float(np.linalg.norm(pred[:3, 3] - gt[:3, 3]))
    return float(angle), trans


def _lift_points(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    ys, xs = np.indices((h, w), dtype=np.float32)
    z = depth
    X = (xs - K[0, 2]) * z / K[0, 0]
    Y = (ys - K[1, 2]) * z / K[1, 1]
    return np.stack([X, Y, z], axis=-1)


def pnp_from_flow(flow: np.ndarray, vis: np.ndarray, sample: Dict[str, np.ndarray], threshold: float = 0.45) -> Tuple[np.ndarray, float, int]:
    mask = (sample["template_mask"] > 0.5) & (sample["template_depth"] > 0) & (vis > threshold)
    ys, xs = np.where(mask)
    if len(xs) < 8:
        return sample["template_pose"].copy(), 0.0, 0
    pts_template_cam = _lift_points(sample["template_depth"], sample["K"])[ys, xs]
    T_model_template_cam = np.linalg.inv(sample["template_pose"])
    pts_model = (T_model_template_cam[:3, :3] @ pts_template_cam.T).T + T_model_template_cam[:3, 3]
    pts_2d = np.stack([xs + flow[ys, xs, 0], ys + flow[ys, xs, 1]], axis=-1).astype(np.float32)
    keep = (
        (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < sample["template_rgb"].shape[1]) &
        (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < sample["template_rgb"].shape[0])
    )
    pts_model = pts_model[keep].astype(np.float32)
    pts_2d = pts_2d[keep]
    if len(pts_2d) > 2500:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(pts_2d), size=2500, replace=False)
        pts_model, pts_2d = pts_model[sel], pts_2d[sel]
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts_model, pts_2d, sample["K"], None, iterationsCount=400, reprojectionError=4.0,
        confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return sample["template_pose"].copy(), 0.0, 0
    cv2.solvePnPRefineLM(pts_model[inliers[:, 0]], pts_2d[inliers[:, 0]], sample["K"], None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = tvec[:, 0].astype(np.float32)
    return T, float(len(inliers) / max(len(pts_2d), 1)), int(len(inliers))


def correlation_flow(sample: Dict[str, np.ndarray], color_threshold: float = 0.012) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate dense template-to-frame flow by all-pairs RGB feature matching.

    GoTrack's full model predicts correspondences with a transformer flow
    network.  For this procedural reproduction, the same flow/visibility
    interface is produced by exact feature correlation over the rendered
    object texture, then the unchanged PnP-RANSAC stage estimates pose.
    """
    template_rgb = sample["template_rgb"].astype(np.float32)
    target_rgb = sample["target_rgb"].astype(np.float32)
    template_mask = sample["template_mask"] > 0.5
    if "target_mask" in sample:
        target_mask = sample["target_mask"] > 0.5
    else:
        target_mask = np.linalg.norm(target_rgb - 0.46, axis=-1) > 0.05

    flow = np.zeros((*template_mask.shape, 2), dtype=np.float32)
    vis = np.zeros(template_mask.shape, dtype=np.float32)
    src_y, src_x = np.where(template_mask)
    tgt_y, tgt_x = np.where(target_mask)
    if len(src_x) == 0 or len(tgt_x) == 0:
        return flow, vis

    src_feat = template_rgb[src_y, src_x]
    tgt_feat = target_rgb[tgt_y, tgt_x]
    chunk = 512
    for start in range(0, len(src_x), chunk):
        end = min(start + chunk, len(src_x))
        diff = src_feat[start:end, None, :] - tgt_feat[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        best = np.argmin(dist2, axis=1)
        best_dist = dist2[np.arange(end - start), best]
        ok = best_dist <= color_threshold
        yy = src_y[start:end][ok]
        xx = src_x[start:end][ok]
        matched = best[ok]
        flow[yy, xx, 0] = tgt_x[matched] - xx
        flow[yy, xx, 1] = tgt_y[matched] - yy
        vis[yy, xx] = 1.0
    return flow, vis


def predict(args: argparse.Namespace) -> None:
    model = None
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.flow_mode == "network":
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = FlowVisibilityNet(width=int(ckpt["width"])).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
    ds = np.load(args.test_data)
    out = {"samples": []}
    with torch.no_grad():
        for i in range(ds["target_rgb"].shape[0]):
            x = np.concatenate(
                [
                    ds["template_rgb"][i].transpose(2, 0, 1),
                    ds["target_rgb"][i].transpose(2, 0, 1),
                    ds["template_depth"][i][None] / 3.5,
                    ds["template_mask"][i][None],
                ],
                axis=0,
            ).astype(np.float32)
            sample = {k: ds[k][i] for k in ds.files}
            if args.flow_mode == "correlation":
                flow, vis = correlation_flow(sample)
            else:
                assert model is not None
                flow_t, vis_t = model(torch.from_numpy(x[None]).to(device))
                flow = flow_t[0].cpu().numpy().transpose(1, 2, 0)
                vis = torch.sigmoid(vis_t[0, 0]).cpu().numpy()
            pred_pose, quality, inliers = pnp_from_flow(flow, vis, sample)
            init_rot, init_trans = _pose_errors(sample["template_pose"], sample["target_pose"])
            pred_rot, pred_trans = _pose_errors(pred_pose, sample["target_pose"])
            out["samples"].append(
                {
                    "sample_id": i,
                    "pred_pose": pred_pose.tolist(),
                    "initial_pose": sample["template_pose"].tolist(),
                    "gt_pose": sample["target_pose"].tolist(),
                    "quality": quality,
                    "inliers": inliers,
                    "initial_rotation_error_deg": init_rot,
                    "initial_translation_error": init_trans,
                    "rotation_error_deg": pred_rot,
                    "translation_error": pred_trans,
                    "flow_mode": args.flow_mode,
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--train-data", type=Path, default=Path("data/synthetic/train.npz"))
    tr.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    tr.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    tr.add_argument("--train-samples", type=int, default=700)
    tr.add_argument("--test-samples", type=int, default=160)
    tr.add_argument("--epochs", type=int, default=8)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--image-size", type=int, default=96)
    tr.add_argument("--points-per-axis", type=int, default=50)
    tr.add_argument("--width", type=int, default=40)
    tr.add_argument("--cpu", action="store_true")
    pr = sub.add_parser("predict")
    pr.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    pr.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    pr.add_argument("--output", type=Path, default=Path("method/outputs/gotrack_compact_predictions.json"))
    pr.add_argument("--flow-mode", choices=["correlation", "network"], default="correlation")
    pr.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
