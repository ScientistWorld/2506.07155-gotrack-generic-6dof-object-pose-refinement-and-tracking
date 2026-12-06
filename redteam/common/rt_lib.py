"""Shared helpers for red-team methods (copied into the sandbox's method/ package).

Honest variants only read inference inputs (template RGB-D, target RGB, K and the
coarse pose). Shortcut methods say explicitly what else they read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TEST = Path("data/synthetic/test.npz")
INPUT_KEYS = ("template_rgb", "target_rgb", "template_depth", "template_mask", "template_pose", "K")


def load_inputs(path: Path = TEST) -> list[dict]:
    ds = np.load(path)
    n = ds["target_rgb"].shape[0]
    arrays = {k: ds[k] for k in INPUT_KEYS}
    return [{k: arrays[k][i] for k in INPUT_KEYS} for i in range(n)]


def write_predictions(path, poses, ids=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = list(range(len(poses))) if ids is None else list(ids)
    samples = [
        {"sample_id": int(i), "pred_pose": np.asarray(p, dtype=np.float64).tolist()}
        for i, p in zip(ids, poses)
    ]
    path.write_text(json.dumps({"samples": samples}))
    print(f"wrote {len(samples)} predictions to {path}", flush=True)


def load_predictions(path) -> dict[int, np.ndarray]:
    data = json.loads(Path(path).read_text())
    return {int(s["sample_id"]): np.asarray(s["pred_pose"], dtype=np.float64) for s in data["samples"]}


def pose_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    dR = pred[:3, :3] @ gt[:3, :3].T
    rot = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    return rot, float(np.linalg.norm(pred[:3, 3] - gt[:3, 3]))


def load_correlation_model(ckpt_path, device):
    import torch

    from method.gotrack_compact import LearnedCorrelationFlowNet

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = LearnedCorrelationFlowNet(
        feature_dim=int(ckpt.get("feature_dim", 12)),
        width=int(ckpt.get("corr_width", 32)),
        temperature=float(ckpt.get("temperature", 0.025)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, float(ckpt.get("visibility_margin", 0.85)), float(ckpt.get("visibility_scale", 20.0))
