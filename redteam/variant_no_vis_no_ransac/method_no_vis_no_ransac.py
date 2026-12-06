"""Weaker variant (key idea removed): no visibility mask and no RANSAC.

Same reference checkpoint and learned flow, but every template pixel's match is
used (the visibility prediction is ignored) and the pose is a single least-squares
EPnP + LM fit over all correspondences instead of PnP-RANSAC. The reference's
plausibility guard and coarse-pose fallback are kept. Reads inference inputs only.
"""

import cv2
import numpy as np
import torch

from method.gotrack_compact import _lift_points, _pose_is_plausible, learned_correlation_flow
from method.rt_lib import load_correlation_model, load_inputs, write_predictions


def pnp_all_points(flow: np.ndarray, s: dict) -> np.ndarray:
    fallback = s["template_pose"].copy()
    lifted = _lift_points(s["template_depth"], s["K"])
    T_inv = np.linalg.inv(s["template_pose"])
    mask = (s["template_mask"] > 0.5) & (s["template_depth"] > 0)
    ys, xs = np.where(mask)
    pts_model = (T_inv[:3, :3] @ lifted[ys, xs].T).T + T_inv[:3, 3]
    pts_2d = np.stack([xs + flow[ys, xs, 0], ys + flow[ys, xs, 1]], axis=-1)
    h, w = s["template_rgb"].shape[:2]
    keep = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
    pts_model = pts_model[keep].astype(np.float64)
    pts_2d = pts_2d[keep].astype(np.float64)
    if len(pts_2d) < 8:
        return fallback
    K = s["K"].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(pts_model, pts_2d, K, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return fallback
    rvec, tvec = cv2.solvePnPRefineLM(pts_model, pts_2d, K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = tvec[:, 0].astype(np.float32)
    return T if _pose_is_plausible(T, s["template_pose"]) else fallback


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vis_margin, vis_scale = load_correlation_model("checkpoints/gotrack_compact.pt", device)
    poses = []
    for s in load_inputs():
        flow, _ = learned_correlation_flow(model, s, device, vis_margin, vis_scale)
        poses.append(pnp_all_points(flow, s))
    write_predictions("method/outputs/no_vis_no_ransac_predictions.json", poses)


if __name__ == "__main__":
    main()
