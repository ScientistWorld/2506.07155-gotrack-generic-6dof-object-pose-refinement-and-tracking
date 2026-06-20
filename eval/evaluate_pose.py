"""Method-agnostic evaluation for synthetic 6DoF pose refinement outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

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


def valid_pose(pose: np.ndarray) -> bool:
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return False
    if not np.allclose(pose[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-3):
        return False
    det = float(np.linalg.det(pose[:3, :3]))
    if not math.isfinite(det) or abs(det - 1.0) > 0.08:
        return False
    return bool(pose[2, 3] > 0.05)


def rotation_delta_deg(a: np.ndarray, b: np.ndarray) -> float:
    dR = a[:3, :3] @ b[:3, :3].T
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))


def summarize(path: Path, test_data: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    ds = np.load(test_data)
    samples = data["samples"]
    if not samples:
        raise ValueError(f"{path} does not contain any samples")
    seen: set[int] = set()
    rot = []
    trans = []
    initial_rot = []
    initial_trans = []
    invalid = []
    implausible_jump = []
    for s in samples:
        idx = int(s["sample_id"])
        if idx in seen:
            raise ValueError(f"{path} contains duplicate sample_id {idx}")
        if idx < 0 or idx >= ds["target_pose"].shape[0]:
            raise ValueError(f"{path} contains out-of-range sample_id {idx}")
        seen.add(idx)
        pred = np.asarray(s["pred_pose"], dtype=np.float32)
        init = ds["template_pose"][idx]
        gt = ds["target_pose"][idx]
        is_valid = valid_pose(pred)
        if is_valid:
            r, t = pose_errors(pred, gt)
            jump_rot = rotation_delta_deg(pred, init)
            jump_trans = float(np.linalg.norm(pred[:3, 3] - init[:3, 3]))
        else:
            r, t = 180.0, 10.0
            jump_rot, jump_trans = 180.0, 10.0
        ir, it = pose_errors(init, gt)
        rot.append(r)
        trans.append(t)
        initial_rot.append(ir)
        initial_trans.append(it)
        invalid.append(not is_valid)
        implausible_jump.append(jump_rot > 90.0 or jump_trans > 1.0)
    success = [r < 10.0 and t < 0.10 for r, t in zip(rot, trans)]
    hard_cutoff = median(initial_rot)
    hard_ids = [i for i, ir in enumerate(initial_rot) if ir >= hard_cutoff]
    hard_success = [success[i] for i in hard_ids]
    degraded = [
        (r > ir + 1.0) or (t > it + 0.01)
        for r, t, ir, it in zip(rot, trans, initial_rot, initial_trans)
    ]
    return {
        "mean_rotation_error_deg": mean(rot),
        "mean_translation_error": mean(trans),
        "median_rotation_error_deg": median(rot),
        "median_translation_error": median(trans),
        "pose_success_10deg_10cm": sum(success) / len(success),
        "hard_pose_success_10deg_10cm": sum(hard_success) / len(hard_success),
        "rotation_auc_30deg": auc(rot, 30.0),
        "translation_auc_30cm": auc(trans, 0.30),
        "mean_rotation_improvement_deg": mean(ir - r for ir, r in zip(initial_rot, rot)),
        "mean_translation_improvement": mean(it - t for it, t in zip(initial_trans, trans)),
        "degradation_rate": sum(degraded) / len(degraded),
        "invalid_pose_rate": sum(invalid) / len(invalid),
        "implausible_pose_jump_rate": sum(implausible_jump) / len(implausible_jump),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gotrack", type=Path, default=Path("method/outputs/gotrack_compact_predictions.json"))
    p.add_argument("--method-name", default="gotrack_compact")
    p.add_argument("--baseline", type=Path, default=Path("baseline/outputs/no_refinement_predictions.json"))
    p.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    p.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    p.add_argument("--experiment-name", default="synthetic_pose_refinement")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    results = {}
    if args.baseline.exists():
        results["coarse_pose"] = summarize(args.baseline, args.test_data)
    if args.gotrack.exists():
        results[args.method_name] = summarize(args.gotrack, args.test_data)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and args.scores.exists():
        payload = json.loads(args.scores.read_text())
        payload.setdefault("experiments", {})
    else:
        payload = {"experiments": {}}
    payload["experiments"][args.experiment_name] = {"results": results}
    args.scores.write_text(json.dumps(payload, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
