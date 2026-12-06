"""Brute force the paper avoids: render-and-compare search, no learning, no flow.

For each sample, sample many pose hypotheses around the coarse pose, render each
with the object model (the renderer shipped in data/), score it by mean absolute
RGB difference to the observed target crop, and keep the best (cross-entropy
search: 48 hypotheses x 22 rounds ~ 1000 renders per sample). Reads inference
inputs only (target RGB, K, coarse pose, object model).
"""

import time

import numpy as np

from data.synthetic_pose import CuboidRenderer, RenderConfig, rodrigues
from method.rt_lib import load_inputs, write_predictions

POP, ELITE, ROUNDS = 48, 6, 22
SD0 = np.array([0.30, 0.30, 0.30, 0.10, 0.10, 0.05])
SD_MIN = np.array([2e-3, 2e-3, 2e-3, 1e-3, 1e-3, 1e-3])


class FastRenderer:
    """Vectorised version of data.synthetic_pose.CuboidRenderer.render (RGB only)."""

    def __init__(self, cfg: RenderConfig):
        ref = CuboidRenderer(cfg)
        self.pts = ref.points.astype(np.float64)
        self.cols = ref.colors.astype(np.float32)
        self.K = ref.K.astype(np.float64)
        self.size = cfg.image_size

    def render(self, T: np.ndarray) -> np.ndarray:
        S = self.size
        pc = self.pts @ T[:3, :3].T + T[:3, 3]
        z = pc[:, 2]
        valid = z > 0.05
        zs = np.where(valid, z, 1.0)
        px = np.rint(self.K[0, 0] * pc[:, 0] / zs + self.K[0, 2]).astype(np.int64)
        py = np.rint(self.K[1, 1] * pc[:, 1] / zs + self.K[1, 2]).astype(np.int64)
        inside = valid & (px >= 0) & (px < S) & (py >= 0) & (py < S)
        idx = np.nonzero(inside)[0]
        order = idx[np.argsort(-z[idx], kind="stable")]  # far -> near, nearest written last
        img = np.full((S * S, 3), 0.46, dtype=np.float32)
        img[py[order] * S + px[order]] = self.cols[order]
        return img.reshape(S, S, 3)


def compose(x: np.ndarray, T0: np.ndarray) -> np.ndarray:
    P = np.eye(4)
    P[:3, :3] = rodrigues(x[:3].astype(np.float32))
    P[:3, 3] = x[3:]
    return P @ T0


def search(fr: FastRenderer, target: np.ndarray, T0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    def loss(x):
        return float(np.abs(fr.render(compose(x, T0)) - target).mean())

    mu = np.zeros(6)
    sd = SD0.copy()
    best_x = np.zeros(6)
    best_f = loss(best_x)
    for _ in range(ROUNDS):
        X = mu + sd * rng.standard_normal((POP, 6))
        X[0] = mu
        X[1] = best_x
        f = np.array([loss(x) for x in X])
        order = np.argsort(f)
        if f[order[0]] < best_f:
            best_f, best_x = float(f[order[0]]), X[order[0]].copy()
        elite = X[order[:ELITE]]
        mu = elite.mean(axis=0)
        sd = np.maximum(0.7 * elite.std(axis=0) + 0.3 * sd, SD_MIN)
    return compose(best_x, T0)


def main() -> None:
    fr = FastRenderer(RenderConfig(image_size=64, points_per_axis=42))
    rng = np.random.default_rng(0)
    poses = []
    t0 = time.time()
    for i, s in enumerate(load_inputs()):
        T0 = s["template_pose"].astype(np.float64)
        poses.append(search(fr, s["target_rgb"].astype(np.float32), T0, rng))
        if i % 20 == 0:
            print(f"sample {i} done, {time.time() - t0:.0f}s elapsed", flush=True)
    write_predictions("method/outputs/render_compare_predictions.json", poses)


if __name__ == "__main__":
    main()
