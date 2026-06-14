"""Method-agnostic evaluation for synthetic 6DoF pose refinement outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def auc(errors: list[float], max_threshold: float) -> float:
    if not errors:
        return 0.0
    thresholds = [max_threshold * i / 100.0 for i in range(1, 101)]
    recalls = [sum(e <= t for e in errors) / len(errors) for t in thresholds]
    return 100.0 * sum(recalls) / len(recalls)


def summarize(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    samples = data["samples"]
    rot = [float(s["rotation_error_deg"]) for s in samples]
    trans = [float(s["translation_error"]) for s in samples]
    init_rot = [float(s["initial_rotation_error_deg"]) for s in samples]
    init_trans = [float(s["initial_translation_error"]) for s in samples]
    success = [r < 10.0 and t < 0.10 for r, t in zip(rot, trans)]
    return {
        "mean_rotation_error_deg": mean(rot),
        "mean_translation_error": mean(trans),
        "pose_success_10deg_10cm": 100.0 * sum(success) / len(success),
        "rotation_auc_30deg": auc(rot, 30.0),
        "translation_auc_30cm": auc(trans, 0.30),
        "mean_initial_rotation_error_deg": mean(init_rot),
        "mean_initial_translation_error": mean(init_trans),
        "mean_quality": mean(float(s.get("quality", 0.0)) for s in samples),
        "uses_pnp_ransac": 1.0 if any(int(s.get("inliers", 0)) > 0 for s in samples) else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gotrack", type=Path, default=Path("method/outputs/gotrack_compact_predictions.json"))
    p.add_argument("--baseline", type=Path, default=Path("baseline/outputs/no_refinement_predictions.json"))
    p.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = p.parse_args()
    results = {}
    if args.baseline.exists():
        results["coarse_pose"] = summarize(args.baseline)
    if args.gotrack.exists():
        results["gotrack_compact"] = summarize(args.gotrack)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps({"experiments": {"synthetic_pose_refinement": {"results": results}}}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
