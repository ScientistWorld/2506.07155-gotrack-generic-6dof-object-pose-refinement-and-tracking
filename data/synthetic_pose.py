"""Procedural RGB-D pose-refinement data for a compact GoTrack reproduction.

The dataset renders an asymmetric textured cuboid from two nearby poses.  The
source view is the coarse-pose template and the target view is the observed
crop.  Ground-truth template-to-target flow and visibility are computed by
tracking surface point IDs through the two z-buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass
class RenderConfig:
    image_size: int = 96
    focal: float = 84.0
    points_per_axis: int = 50
    seed: int = 7


def intrinsics(cfg: RenderConfig) -> np.ndarray:
    c = (cfg.image_size - 1) / 2.0
    return np.array([[cfg.focal, 0.0, c], [0.0, cfg.focal, c], [0.0, 0.0, 1.0]], dtype=np.float32)


def _face_points(cfg: RenderConfig) -> Tuple[np.ndarray, np.ndarray]:
    n = cfg.points_per_axis
    lin = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin)
    faces = []
    colors = []
    face_defs = [
        (0, 0.5, (0.92, 0.18, 0.14)),
        (0, -0.5, (0.10, 0.55, 0.90)),
        (1, 0.5, (0.15, 0.78, 0.25)),
        (1, -0.5, (0.95, 0.78, 0.16)),
        (2, 0.5, (0.82, 0.20, 0.86)),
        (2, -0.5, (0.12, 0.78, 0.74)),
    ]
    for face_idx, (axis, value, base) in enumerate(face_defs):
        pts = np.zeros((n * n, 3), dtype=np.float32)
        other = [a for a in range(3) if a != axis]
        pts[:, axis] = value
        pts[:, other[0]] = uu.reshape(-1)
        pts[:, other[1]] = vv.reshape(-1)
        u = uu.reshape(-1) + 0.5
        v = vv.reshape(-1) + 0.5
        base_arr = np.asarray(base, dtype=np.float32)
        face_code = (face_idx + 1) / 7.0
        # Unique continuous texture makes correspondence estimation non-trivial
        # but identifiable, similar to textured real objects in the paper.
        col = np.stack(
            [
                0.58 * base_arr[0] + 0.24 * u + 0.18 * face_code,
                0.58 * base_arr[1] + 0.24 * v + 0.18 * ((face_idx * 2 + 1) / 13.0),
                0.58 * base_arr[2] + 0.12 * u + 0.12 * v + 0.18 * ((face_idx * 3 + 2) / 19.0),
            ],
            axis=1,
        )
        col = np.clip(col, 0, 1)
        faces.append(pts)
        colors.append(col.astype(np.float32))
    return np.concatenate(faces, axis=0), np.concatenate(colors, axis=0)


def rodrigues(vec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(vec))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float32)
    k = vec.astype(np.float32) / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + math.sin(theta) * kx + (1 - math.cos(theta)) * (kx @ kx)).astype(np.float32)


def random_pose(rng: np.random.Generator, rot_scale: float = 0.65, trans_xy: float = 0.13) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = rodrigues(rng.normal(0, rot_scale, size=3).astype(np.float32))
    T[:3, 3] = np.array(
        [rng.uniform(-trans_xy, trans_xy), rng.uniform(-trans_xy, trans_xy), rng.uniform(2.3, 3.1)],
        dtype=np.float32,
    )
    return T


def perturb_pose(T: np.ndarray, rng: np.random.Generator, rot_sigma: float, trans_sigma: float) -> np.ndarray:
    P = np.eye(4, dtype=np.float32)
    P[:3, :3] = rodrigues(rng.normal(0, rot_sigma, size=3).astype(np.float32))
    P[:3, 3] = rng.normal(0, trans_sigma, size=3).astype(np.float32)
    P[2, 3] *= 0.35
    return (P @ T).astype(np.float32)


class CuboidRenderer:
    def __init__(self, cfg: RenderConfig):
        self.cfg = cfg
        self.points, self.colors = _face_points(cfg)
        self.K = intrinsics(cfg)

    def render(self, T_cam_model: np.ndarray) -> Dict[str, np.ndarray]:
        size = self.cfg.image_size
        pts_cam = (T_cam_model[:3, :3] @ self.points.T).T + T_cam_model[:3, 3][None, :]
        valid = pts_cam[:, 2] > 0.05
        uv = (self.K @ pts_cam.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        pix = np.rint(uv).astype(np.int32)
        inside = valid & (pix[:, 0] >= 0) & (pix[:, 0] < size) & (pix[:, 1] >= 0) & (pix[:, 1] < size)
        order = np.argsort(pts_cam[:, 2])[::-1]

        rgb = np.full((size, size, 3), 0.46, dtype=np.float32)
        depth = np.zeros((size, size), dtype=np.float32)
        mask = np.zeros((size, size), dtype=bool)
        point_id = np.full((size, size), -1, dtype=np.int32)
        for idx in order:
            if not inside[idx]:
                continue
            x, y = pix[idx]
            rgb[y, x] = self.colors[idx]
            depth[y, x] = pts_cam[idx, 2]
            mask[y, x] = True
            point_id[y, x] = idx
        return {"rgb": rgb, "depth": depth, "mask": mask, "point_id": point_id, "uv": uv.astype(np.float32)}

    def sample_pair(self, rng: np.random.Generator, rot_sigma: float = 0.22, trans_sigma: float = 0.08) -> Dict[str, np.ndarray]:
        target_pose = random_pose(rng)
        template_pose = perturb_pose(target_pose, rng, rot_sigma=rot_sigma, trans_sigma=trans_sigma)
        src = self.render(template_pose)
        tgt = self.render(target_pose)
        size = self.cfg.image_size
        flow = np.zeros((size, size, 2), dtype=np.float32)
        vis = np.zeros((size, size), dtype=np.float32)
        target_locs = {}
        ys, xs = np.where(tgt["point_id"] >= 0)
        for y, x in zip(ys, xs):
            target_locs[int(tgt["point_id"][y, x])] = (x, y)
        ys, xs = np.where(src["point_id"] >= 0)
        for y, x in zip(ys, xs):
            pid = int(src["point_id"][y, x])
            if pid in target_locs:
                tx, ty = target_locs[pid]
                flow[y, x] = [tx - x, ty - y]
                vis[y, x] = 1.0
        return {
            "template_rgb": src["rgb"],
            "target_rgb": tgt["rgb"],
            "target_depth": tgt["depth"],
            "target_mask": tgt["mask"].astype(np.float32),
            "template_depth": src["depth"],
            "template_mask": src["mask"].astype(np.float32),
            "flow": flow,
            "visibility": vis,
            "target_pose": target_pose,
            "template_pose": template_pose,
            "K": self.K,
        }


def save_npz_dataset(
    path: Path,
    count: int,
    cfg: RenderConfig,
    seed: int,
    rot_sigma: float = 0.22,
    trans_sigma: float = 0.08,
) -> None:
    rng = np.random.default_rng(seed)
    renderer = CuboidRenderer(cfg)
    samples = [renderer.sample_pair(rng, rot_sigma=rot_sigma, trans_sigma=trans_sigma) for _ in range(count)]
    packed = {k: np.stack([s[k] for s in samples]) for k in samples[0].keys()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **packed)
