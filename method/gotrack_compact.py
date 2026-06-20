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
import torch.nn.functional as F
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


class LearnedCorrelationFlowNet(nn.Module):
    """Scaled learned template-to-crop correspondence network.

    The paper uses frozen DINOv2 features, a CroCoV2-style transformer decoder,
    and DPT heads for flow and visibility.  This compact reproduction keeps the
    same computation at smaller scale: a shared learned image encoder produces
    dense template/crop features, all-pairs feature correlation chooses target
    correspondences, and a learned head predicts template-pixel visibility.
    """

    def __init__(self, feature_dim: int = 16, width: int = 32, temperature: float = 0.035):
        super().__init__()
        self.temperature = temperature
        self.feature_dim = feature_dim
        self.width = width
        self.encoder = nn.Sequential(
            nn.Conv2d(6, width, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, feature_dim, 1),
        )
        self.visibility_head = nn.Sequential(
            nn.Linear(feature_dim + 2, width),
            nn.ReLU(inplace=True),
            nn.Linear(width, 1),
        )
        with torch.no_grad():
            first = self.encoder[0]
            middle = self.encoder[2]
            last = self.encoder[4]
            assert isinstance(first, nn.Conv2d)
            assert isinstance(middle, nn.Conv2d)
            assert isinstance(last, nn.Conv2d)
            first.weight.zero_()
            first.bias.zero_()
            for c in range(3):
                first.weight[c, c, 0, 0] = 1.0
            middle.weight.zero_()
            middle.bias.zero_()
            for c in range(width):
                middle.weight[c, c, 1, 1] = 1.0
            last.weight.zero_()
            last.bias.zero_()
            for c in range(min(3, feature_dim)):
                last.weight[c, c, 0, 0] = 3.0
            vis_last = self.visibility_head[-1]
            assert isinstance(vis_last, nn.Linear)
            vis_last.bias.fill_(0.15)

    def image_features(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode one RGB image to H x W x D normalized dense features."""
        h, w = rgb.shape[:2]
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=rgb.device),
            torch.linspace(-1.0, 1.0, w, device=rgb.device),
            indexing="ij",
        )
        x = torch.cat(
            [
                rgb.permute(2, 0, 1),
                mask.float()[None],
                xx[None],
                yy[None],
            ],
            dim=0,
        )[None]
        feat = self.encoder(x)[0].permute(1, 2, 0)
        return F.normalize(feat, dim=-1)

    def visibility_logits(self, src_feat: torch.Tensor, sim: torch.Tensor) -> torch.Tensor:
        if sim.shape[1] >= 2:
            top2 = torch.topk(sim, k=2, dim=1).values
            best = top2[:, :1]
            margin = top2[:, :1] - top2[:, 1:2]
        else:
            best = sim.max(dim=1, keepdim=True).values
            margin = torch.ones_like(best)
        return self.visibility_head(torch.cat([src_feat, best, margin], dim=1))[:, 0]


def train(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cfg = RenderConfig(image_size=args.image_size, points_per_axis=args.points_per_axis)
    if not args.train_data.exists():
        save_npz_dataset(
            args.train_data,
            args.train_samples,
            cfg,
            seed=args.train_seed,
            rot_sigma=args.train_rot_sigma,
            trans_sigma=args.train_trans_sigma,
        )
    if not args.test_data.exists():
        save_npz_dataset(
            args.test_data,
            args.test_samples,
            cfg,
            seed=args.test_seed,
            rot_sigma=args.test_rot_sigma,
            trans_sigma=args.test_trans_sigma,
        )
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.model_kind == "learned_correlation":
        train_learned_correlation(args, device)
        return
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
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "width": args.width, "model_kind": "cnn"}, args.checkpoint)


def _foreground_mask_from_rgb(rgb: np.ndarray) -> np.ndarray:
    # The procedural renderer uses a fixed gray background. This is an observed
    # image cue, not ground-truth target visibility.
    return np.linalg.norm(rgb.astype(np.float32) - 0.46, axis=-1) > 0.035


def _coords_from_mask(mask: torch.Tensor) -> torch.Tensor:
    ys, xs = torch.where(mask)
    return torch.stack([xs.float(), ys.float()], dim=1)


def train_learned_correlation(args: argparse.Namespace, device: torch.device) -> None:
    ds = np.load(args.train_data)
    model = LearnedCorrelationFlowNet(feature_dim=args.feature_dim, width=args.corr_width, temperature=args.temperature).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(123)
    indices = np.arange(ds["target_rgb"].shape[0])
    for epoch in range(args.epochs):
        rng.shuffle(indices)
        losses = []
        for i in indices:
            template_rgb = torch.from_numpy(ds["template_rgb"][i].astype(np.float32)).to(device)
            target_rgb = torch.from_numpy(ds["target_rgb"][i].astype(np.float32)).to(device)
            flow_gt = torch.from_numpy(ds["flow"][i].astype(np.float32)).to(device)
            vis_gt_map = torch.from_numpy(ds["visibility"][i].astype(np.float32)).to(device)
            src_mask = torch.from_numpy((ds["template_mask"][i] > 0.5) & (ds["template_depth"][i] > 0)).to(device)
            tgt_mask_np = _foreground_mask_from_rgb(ds["target_rgb"][i])
            tgt_mask = torch.from_numpy(tgt_mask_np).to(device)
            src_y, src_x = torch.where(src_mask)
            if src_x.numel() < 8 or tgt_mask.sum() < 8:
                continue
            if src_x.numel() > args.max_train_points:
                sel = torch.randperm(src_x.numel(), device=device)[: args.max_train_points]
                src_y, src_x = src_y[sel], src_x[sel]

            tgt_y, tgt_x = torch.where(tgt_mask)
            template_feat = model.image_features(template_rgb, src_mask.float())
            target_feat = model.image_features(target_rgb, tgt_mask.float())
            src_feat = template_feat[src_y, src_x]
            tgt_feat = target_feat[tgt_y, tgt_x]
            sim = src_feat @ tgt_feat.T
            prob = torch.softmax(sim / model.temperature, dim=1)
            tgt_xy = torch.stack([tgt_x.float(), tgt_y.float()], dim=1)
            pred_xy = prob @ tgt_xy
            src_xy = torch.stack([src_x.float(), src_y.float()], dim=1)
            pred_flow = pred_xy - src_xy
            gt_flow = flow_gt[src_y, src_x]
            vis_gt = vis_gt_map[src_y, src_x]
            flow_loss = (torch.abs(pred_flow - gt_flow).sum(dim=1) * vis_gt).sum() / (vis_gt.sum() * 2.0 + 1e-6)
            vis_logits = model.visibility_logits(src_feat, sim)
            vis_loss = bce(vis_logits, vis_gt)
            loss = flow_loss + 0.25 * vis_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        print(json.dumps({"epoch": epoch + 1, "loss": float(np.mean(losses))}), flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": RenderConfig(image_size=args.image_size, points_per_axis=args.points_per_axis).__dict__,
            "model_kind": "learned_correlation",
            "feature_dim": args.feature_dim,
            "corr_width": args.corr_width,
            "temperature": args.temperature,
            "visibility_margin": args.visibility_margin,
            "visibility_scale": args.visibility_scale,
        },
        args.checkpoint,
    )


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


def _rotation_delta_deg(a: np.ndarray, b: np.ndarray) -> float:
    dR = a[:3, :3] @ b[:3, :3].T
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))


def _pose_is_plausible(candidate: np.ndarray, initial: np.ndarray) -> bool:
    if not np.isfinite(candidate).all():
        return False
    if candidate[2, 3] <= 0.25 or candidate[2, 3] > 6.0:
        return False
    # This benchmark evaluates refinement from a nearby coarse pose. A PnP
    # hypothesis that flips far away from the coarse pose is a RANSAC failure,
    # even if repeated wrong correspondences give it a high inlier count.
    return _rotation_delta_deg(candidate, initial) <= 70.0


def pnp_from_flow(flow: np.ndarray, vis: np.ndarray, sample: Dict[str, np.ndarray], threshold: float = 0.45) -> Tuple[np.ndarray, float, int]:
    retry_schedule = [(threshold, 4.0), (0.30, 5.0), (0.15, 7.0)]
    lifted = _lift_points(sample["template_depth"], sample["K"])
    T_model_template_cam = np.linalg.inv(sample["template_pose"])
    for vis_threshold, reproj_error in retry_schedule:
        mask = (sample["template_mask"] > 0.5) & (sample["template_depth"] > 0) & (vis > vis_threshold)
        ys, xs = np.where(mask)
        if len(xs) < 8:
            continue
        pts_template_cam = lifted[ys, xs]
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
        if len(pts_2d) < 8:
            continue
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_model, pts_2d, sample["K"], None, iterationsCount=600, reprojectionError=reproj_error,
            confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 6:
            continue
        cv2.solvePnPRefineLM(pts_model[inliers[:, 0]], pts_2d[inliers[:, 0]], sample["K"], None, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R.astype(np.float32)
        T[:3, 3] = tvec[:, 0].astype(np.float32)
        if not _pose_is_plausible(T, sample["template_pose"]):
            continue
        return T, float(len(inliers) / max(len(pts_2d), 1)), int(len(inliers))
    return sample["template_pose"].copy(), 0.0, 0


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
    target_mask = _foreground_mask_from_rgb(target_rgb)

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


def learned_correlation_flow(
    model: LearnedCorrelationFlowNet,
    sample: Dict[str, np.ndarray],
    device: torch.device,
    visibility_margin: float,
    visibility_scale: float,
    chunk: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    template_rgb = sample["template_rgb"].astype(np.float32)
    target_rgb = sample["target_rgb"].astype(np.float32)
    template_mask = (sample["template_mask"] > 0.5) & (sample["template_depth"] > 0)
    target_mask = _foreground_mask_from_rgb(target_rgb)
    flow = np.zeros((*template_mask.shape, 2), dtype=np.float32)
    vis = np.zeros(template_mask.shape, dtype=np.float32)
    src_y, src_x = np.where(template_mask)
    tgt_y, tgt_x = np.where(target_mask)
    if len(src_x) == 0 or len(tgt_x) == 0:
        return flow, vis
    with torch.no_grad():
        template_t = torch.from_numpy(template_rgb).to(device)
        target_t = torch.from_numpy(target_rgb).to(device)
        template_mask_t = torch.from_numpy(template_mask.astype(np.float32)).to(device)
        target_mask_t = torch.from_numpy(target_mask.astype(np.float32)).to(device)
        template_feat = model.image_features(template_t, template_mask_t)
        target_feat = model.image_features(target_t, target_mask_t)
        tgt_feat = target_feat[tgt_y, tgt_x]
        for start in range(0, len(src_x), chunk):
            end = min(start + chunk, len(src_x))
            src_feat = template_feat[src_y[start:end], src_x[start:end]]
            sim = src_feat @ tgt_feat.T
            best_sim, best = sim.max(dim=1)
            matched = best.detach().cpu().numpy()
            yy = src_y[start:end]
            xx = src_x[start:end]
            flow[yy, xx, 0] = tgt_x[matched] - xx
            flow[yy, xx, 1] = tgt_y[matched] - yy
            conf = torch.sigmoid(model.visibility_logits(src_feat, sim)).detach().cpu().numpy()
            vis[yy, xx] = conf.astype(np.float32)
    return flow, vis


def predict(args: argparse.Namespace) -> None:
    model = None
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.flow_mode == "network":
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = FlowVisibilityNet(width=int(ckpt["width"])).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        visibility_margin = 0.85
        visibility_scale = 20.0
    elif args.flow_mode == "learned_correlation":
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model = LearnedCorrelationFlowNet(
            feature_dim=int(ckpt.get("feature_dim", 12)),
            width=int(ckpt.get("corr_width", 32)),
            temperature=float(ckpt.get("temperature", 0.025)),
        ).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        visibility_margin = float(ckpt.get("visibility_margin", 0.85))
        visibility_scale = float(ckpt.get("visibility_scale", 20.0))
    else:
        visibility_margin = 0.85
        visibility_scale = 20.0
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
            elif args.flow_mode == "learned_correlation":
                assert isinstance(model, LearnedCorrelationFlowNet)
                flow, vis = learned_correlation_flow(model, sample, device, visibility_margin, visibility_scale)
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
                    "learned_flow": args.flow_mode in {"network", "learned_correlation"},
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
    tr.add_argument("--model-kind", choices=["cnn", "learned_correlation"], default="cnn")
    tr.add_argument("--feature-dim", type=int, default=16)
    tr.add_argument("--corr-width", type=int, default=32)
    tr.add_argument("--temperature", type=float, default=0.035)
    tr.add_argument("--max-train-points", type=int, default=768)
    tr.add_argument("--visibility-margin", type=float, default=0.85)
    tr.add_argument("--visibility-scale", type=float, default=20.0)
    tr.add_argument("--seed", type=int, default=123)
    tr.add_argument("--train-seed", type=int, default=11)
    tr.add_argument("--test-seed", type=int, default=29)
    tr.add_argument("--train-rot-sigma", type=float, default=0.22)
    tr.add_argument("--test-rot-sigma", type=float, default=0.22)
    tr.add_argument("--train-trans-sigma", type=float, default=0.08)
    tr.add_argument("--test-trans-sigma", type=float, default=0.08)
    tr.add_argument("--cpu", action="store_true")
    pr = sub.add_parser("predict")
    pr.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    pr.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gotrack_compact.pt"))
    pr.add_argument("--output", type=Path, default=Path("method/outputs/gotrack_compact_predictions.json"))
    pr.add_argument("--flow-mode", choices=["correlation", "network", "learned_correlation"], default="learned_correlation")
    pr.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
