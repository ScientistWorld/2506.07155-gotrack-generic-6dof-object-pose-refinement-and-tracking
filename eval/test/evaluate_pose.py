"""Held-out test-slice scorer for synthetic 6DoF pose refinement outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

SLICE_NAME = "test"
SLICE_PARITY = 1
EXPERIMENT = "synthetic_pose_refinement"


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


def method_name_from_path(path: Path) -> str:
    name = path.stem
    suffix = "_predictions"
    if name.endswith(suffix):
        name = name[: -len(suffix)]
    return name


def discover_prediction_files(outputs_dir: Path) -> dict[str, Path]:
    if not outputs_dir.exists():
        return {}
    files = {}
    for path in sorted(outputs_dir.glob("*_predictions.json")):
        files[method_name_from_path(path)] = path
    return files


def load_prediction_samples(path: Path) -> dict[int, dict]:
    data = json.loads(path.read_text())
    samples = data.get("samples", [])
    if not samples:
        raise ValueError(f"{path} does not contain any samples")
    indexed: dict[int, dict] = {}
    for sample in samples:
        idx = int(sample["sample_id"])
        if idx in indexed:
            raise ValueError(f"{path} contains duplicate sample_id {idx}")
        indexed[idx] = sample
    return indexed


def summarize(path: Path, test_data: Path) -> dict[str, float]:
    ds = np.load(test_data)
    target_pose = ds["target_pose"]
    selected_ids = [idx for idx in range(target_pose.shape[0]) if idx % 2 == SLICE_PARITY]
    if not selected_ids:
        raise ValueError(f"{test_data} has no {SLICE_NAME} slice samples")

    samples = load_prediction_samples(path)
    missing_ids = [idx for idx in selected_ids if idx not in samples]
    if missing_ids:
        preview = ", ".join(str(idx) for idx in missing_ids[:10])
        raise ValueError(f"{path} is missing {SLICE_NAME} sample_id values: {preview}")

    rot = []
    trans = []
    learned_flow = []
    inliers = []
    for idx in selected_ids:
        sample = samples[idx]
        pred = np.asarray(sample["pred_pose"], dtype=np.float32)
        gt = target_pose[idx]
        r, t = pose_errors(pred, gt)
        rot.append(r)
        trans.append(t)
        learned_flow.append(bool(sample.get("learned_flow", False)))
        inliers.append(int(sample.get("inliers", 0)))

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


def train_score_methods(train_scores: Path) -> list[str]:
    if not train_scores.exists():
        return []
    data = json.loads(train_scores.read_text())
    results = data.get("experiments", {}).get(EXPERIMENT, {}).get("results", {})
    return list(results.keys())


def build_method_paths(args: argparse.Namespace) -> dict[str, Path]:
    discovered = discover_prediction_files(args.outputs_dir)
    if args.prediction is not None:
        if not args.prediction.exists():
            raise FileNotFoundError(args.prediction)
        discovered[args.method_name or method_name_from_path(args.prediction)] = args.prediction

    requested_names = train_score_methods(args.train_scores)
    if not requested_names:
        requested_names = ["coarse_pose"] if args.baseline.exists() else []
        requested_names.extend(name for name in discovered if name not in requested_names)

    methods: dict[str, Path] = {}
    for name in requested_names:
        if name == "coarse_pose":
            if not args.baseline.exists():
                raise FileNotFoundError(args.baseline)
            methods[name] = args.baseline
            continue
        if name not in discovered:
            raise FileNotFoundError(f"No prediction file found for train-scored method {name!r}")
        methods[name] = discovered[name]
    return methods


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", type=Path, default=None)
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--baseline", type=Path, default=Path("baseline/outputs/no_refinement_predictions.json"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("method/outputs"))
    parser.add_argument("--test-data", type=Path, default=Path("data/synthetic/test.npz"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    methods = build_method_paths(args)
    if not methods:
        raise FileNotFoundError("No prediction JSON files found to score")

    results = {name: summarize(path, args.test_data) for name, path in methods.items()}
    payload = {"experiments": {EXPERIMENT: {"results": results}}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"slice": SLICE_NAME, "results": results}, indent=2))


if __name__ == "__main__":
    main()
