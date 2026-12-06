"""Hidden-test scorer for 6DoF pose refinement.

Scores every method directory under method/outputs/ (each holding a
predictions_test.json) against ground truth that lives only in eval/test/.
Everything compared against is fixed here: ground-truth poses, coarse poses
(the `coarse_pose` baseline is computed from them, not read from any file a
method writes), object geometry, intrinsics, test size and thresholds.

Only predicted 4x4 poses are read from a method's file. A run is failed - and
receives the worst value of every metric in every experiment - when its file is
missing or unreadable, an instance id is missing, or any pose is not a finite
rigid transform (orthonormal rotation, det +1, last row 0 0 0 1, object in
front of the camera).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANSWERS = HERE / "answers.npz"
PREDICTION_FILE = "predictions_test.json"
BASELINE = "coarse_pose"

MSPD_THRESHOLDS_PX = np.arange(1, 11, dtype=np.float64)  # 1..10 px on 96 px crops
MSSD_THRESHOLDS_REL = np.arange(1, 11, dtype=np.float64) * 0.05  # 5%..50% of diameter
DEGRADE_MSPD_PX = 1.0
DEGRADE_MSSD_REL = 0.05

METRICS = {
    "refinement": ("ar", "ar_mspd", "ar_mssd", "degradation_rate"),
    "multi_hypothesis": ("ar", "ar_mspd", "ar_mssd"),
}
WORST = {"ar": 0.0, "ar_mspd": 0.0, "ar_mssd": 0.0, "degradation_rate": 1.0}


class RunFailed(Exception):
    pass


def load_answers(path: Path = ANSWERS) -> dict:
    with np.load(path, allow_pickle=False) as a:
        return {k: np.array(a[k]) for k in a.files}


def check_pose(raw) -> np.ndarray:
    try:
        P = np.asarray(raw, dtype=np.float64)
    except Exception as exc:  # noqa: BLE001
        raise RunFailed(f"pose is not numeric ({exc})") from exc
    if P.shape != (4, 4) or not np.isfinite(P).all():
        raise RunFailed("pose is not a finite 4x4 matrix")
    if np.abs(P[3] - np.array([0.0, 0.0, 0.0, 1.0])).max() > 1e-4:
        raise RunFailed("last pose row is not [0, 0, 0, 1]")
    R = P[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3 or np.linalg.det(R) < 0.99:
        raise RunFailed("rotation block is not a proper orthonormal rotation")
    if P[2, 3] <= 0.1:
        raise RunFailed("object is not in front of the camera")
    return P


def pose_errors(P: np.ndarray, G: np.ndarray, pts: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    Xp = pts @ P[:3, :3].T + P[:3, 3]
    Xg = pts @ G[:3, :3].T + G[:3, 3]
    mssd = float(np.linalg.norm(Xp - Xg, axis=1).max())
    if (Xp[:, 2] <= 1e-6).any():
        return mssd, math.inf
    up = Xp[:, :2] / Xp[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    ug = Xg[:, :2] / Xg[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    mspd = float(np.linalg.norm(up - ug, axis=1).max())
    return mssd, mspd


def accuracy(poses: list[np.ndarray], gt: np.ndarray, objects: np.ndarray, ans: dict):
    K = ans["K"]
    pts_all = ans["model_points"]
    diam = ans["diameters"]
    mssd = np.empty(len(poses))
    mspd = np.empty(len(poses))
    rel = np.empty(len(poses))
    for i, P in enumerate(poses):
        ob = int(objects[i])
        mssd[i], mspd[i] = pose_errors(P, gt[i], pts_all[ob], K)
        rel[i] = diam[ob]
    r_mssd = (mssd[:, None] < MSSD_THRESHOLDS_REL[None, :] * rel[:, None]).mean(axis=1)
    r_mspd = (mspd[:, None] < MSPD_THRESHOLDS_PX[None, :]).mean(axis=1)
    return mssd, mspd, rel, 100.0 * float(r_mssd.mean()), 100.0 * float(r_mspd.mean())


def coarse_poses(ans: dict) -> dict[str, list[np.ndarray]]:
    return {
        "refinement": [np.asarray(p) for p in ans["ref_init_pose"]],
        "multi_hypothesis": [np.asarray(h[0]) for h in ans["mh_init_poses"]],
    }


def score_poses(poses: dict[str, list[np.ndarray]], ans: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    mssd, mspd, rel, ar_mssd, ar_mspd = accuracy(poses["refinement"], ans["ref_gt_pose"], ans["ref_object"], ans)
    init = [np.asarray(p) for p in ans["ref_init_pose"]]
    mssd0, mspd0, _, _, _ = accuracy(init, ans["ref_gt_pose"], ans["ref_object"], ans)
    degraded = (mspd > mspd0 + DEGRADE_MSPD_PX) | (mssd > mssd0 + DEGRADE_MSSD_REL * rel)
    out["refinement"] = {
        "ar": 0.5 * (ar_mssd + ar_mspd),
        "ar_mspd": ar_mspd,
        "ar_mssd": ar_mssd,
        "degradation_rate": float(degraded.mean()),
    }
    _, _, _, ar_mssd, ar_mspd = accuracy(poses["multi_hypothesis"], ans["mh_gt_pose"], ans["mh_object"], ans)
    out["multi_hypothesis"] = {"ar": 0.5 * (ar_mssd + ar_mspd), "ar_mspd": ar_mspd, "ar_mssd": ar_mssd}
    return out


def worst_scores() -> dict[str, dict[str, float]]:
    return {exp: {m: WORST[m] for m in metrics} for exp, metrics in METRICS.items()}


def read_method_poses(path: Path, ans: dict) -> dict[str, list[np.ndarray]]:
    if not path.is_file():
        raise RunFailed(f"{path} not found")
    try:
        data = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise RunFailed(f"{path} is not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise RunFailed("predictions file must hold a JSON object")
    counts = {"refinement": len(ans["ref_gt_pose"]), "multi_hypothesis": len(ans["mh_gt_pose"])}
    poses: dict[str, list[np.ndarray]] = {}
    for exp, n in counts.items():
        block = data.get(exp)
        if not isinstance(block, dict):
            raise RunFailed(f"missing '{exp}' block")
        out = []
        for i in range(n):
            if str(i) not in block:
                raise RunFailed(f"{exp}: missing instance {i}")
            out.append(check_pose(block[str(i)]))
        poses[exp] = out
    return poses


def discover_methods(outputs_dir: Path) -> dict[str, Path]:
    methods: dict[str, Path] = {}
    if not outputs_dir.is_dir():
        return methods
    for d in sorted(outputs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        name = d.name if d.name != BASELINE else f"outputs_{d.name}"
        methods[name] = d / PREDICTION_FILE
    return methods


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", type=Path, default=Path("method/outputs"))
    p.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    args = p.parse_args()

    ans = load_answers()
    results: dict[str, dict[str, dict[str, float]]] = {exp: {} for exp in METRICS}
    status: dict[str, str] = {}

    base = score_poses(coarse_poses(ans), ans)
    for exp in METRICS:
        results[exp][BASELINE] = base[exp]
    status[BASELINE] = "ok (computed by eval/test from the hidden coarse poses)"

    for name, path in discover_methods(args.outputs_dir).items():
        try:
            scores = score_poses(read_method_poses(path, ans), ans)
            status[name] = "ok"
        except Exception as exc:  # noqa: BLE001 - any failure scores the run as failed
            scores = worst_scores()
            status[name] = f"FAILED: {exc}"
        for exp in METRICS:
            results[exp][name] = scores[exp]

    payload = {"experiments": {exp: {"results": results[exp]} for exp in METRICS}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.scores.with_name(args.scores.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, args.scores)
    print(json.dumps({"status": status, "experiments": payload["experiments"]}, indent=2))


if __name__ == "__main__":
    main()
