"""Baseline that keeps the coarse template pose unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.synthetic_pose import RenderConfig, save_npz_dataset


def pose_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    dR = pred[:3, :3] @ gt[:3, :3].T
    rot = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    trans = float(np.linalg.norm(pred[:3, 3] - gt[:3, 3]))
    return rot, trans


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    p.add_argument("--output", type=Path, default=Path("baseline/outputs/no_refinement_predictions.json"))
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--points-per-axis", type=int, default=50)
    p.add_argument("--samples", type=int, default=160)
    p.add_argument("--seed", type=int, default=29)
    p.add_argument("--rot-sigma", type=float, default=0.22)
    p.add_argument("--trans-sigma", type=float, default=0.08)
    args = p.parse_args()
    if not args.test_data.exists():
        save_npz_dataset(
            args.test_data,
            count=args.samples,
            cfg=RenderConfig(image_size=args.image_size, points_per_axis=args.points_per_axis),
            seed=args.seed,
            rot_sigma=args.rot_sigma,
            trans_sigma=args.trans_sigma,
        )
    ds = np.load(args.test_data)
    samples = []
    for i in range(ds["target_pose"].shape[0]):
        pred = ds["template_pose"][i]
        gt = ds["target_pose"][i]
        rot, trans = pose_errors(pred, gt)
        samples.append(
            {
                "sample_id": i,
                "pred_pose": pred.tolist(),
                "initial_pose": pred.tolist(),
                "gt_pose": gt.tolist(),
                "quality": 0.0,
                "inliers": 0,
                "initial_rotation_error_deg": rot,
                "initial_translation_error": trans,
                "rotation_error_deg": rot,
                "translation_error": trans,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"samples": samples}, indent=2))


if __name__ == "__main__":
    main()
