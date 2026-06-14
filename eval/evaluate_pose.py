"""Method-agnostic evaluation for synthetic 6DoF pose refinement outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def auc(errors: list[float], max_threshold: float) -> float:
    if not errors:
        return 0.0
    thresholds = [max_threshold * i / 100.0 for i in range(1, 101)]
    recalls = [sum(e <= t for e in errors) / len(errors) for t in thresholds]
    return 100.0 * sum(recalls) / len(recalls)


def pose_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    dR = pred[:3, :3] @ gt[:3, :3].T
    rot = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    trans = float(np.linalg.norm(pred[:3, 3] - gt[:3, 3]))
    return rot, trans


def summarize(path: Path, test_data: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    ds = np.load(test_data)
    samples = data["samples"]
    if not samples:
        raise ValueError(f"{path} does not contain any samples")
    seen: set[int] = set()
    rot = []
    trans = []
    learned_flow = []
    inliers = []
    for s in samples:
        idx = int(s["sample_id"])
        if idx in seen:
            raise ValueError(f"{path} contains duplicate sample_id {idx}")
        if idx < 0 or idx >= ds["target_pose"].shape[0]:
            raise ValueError(f"{path} contains out-of-range sample_id {idx}")
        seen.add(idx)
        pred = np.asarray(s["pred_pose"], dtype=np.float32)
        gt = ds["target_pose"][idx]
        r, t = pose_errors(pred, gt)
        rot.append(r)
        trans.append(t)
        learned_flow.append(bool(s.get("learned_flow", False)))
        inliers.append(int(s.get("inliers", 0)))
    success = [r < 10.0 and t < 0.10 for r, t in zip(rot, trans)]
    return {
        "mean_rotation_error_deg": mean(rot),
        "mean_translation_error": mean(trans),
        "pose_success_10deg_10cm": 100.0 * sum(success) / len(success),
        "rotation_auc_30deg": auc(rot, 30.0),
        "translation_auc_30cm": auc(trans, 0.30),
        "uses_pnp_ransac": sum(v > 0 for v in inliers) / len(inliers),
        "uses_learned_flow": sum(learned_flow) / len(learned_flow),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gotrack", type=Path, default=Path("method/outputs/gotrack_compact_predictions.json"))
    p.add_argument("--method-name", default="gotrack_compact")
    p.add_argument("--baseline", type=Path, default=Path("baseline/outputs/no_refinement_predictions.json"))
    p.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    p.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = p.parse_args()
    results = {}
    if args.baseline.exists():
        results["coarse_pose"] = summarize(args.baseline, args.test_data)
    if args.gotrack.exists():
        results[args.method_name] = summarize(args.gotrack, args.test_data)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps({"experiments": {"synthetic_pose_refinement": {"results": results}}}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
