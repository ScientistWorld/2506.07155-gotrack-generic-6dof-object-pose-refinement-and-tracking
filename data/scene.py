"""Procedural unseen-object 6DoF pose-refinement scenes.

Public data module (no dependency on method/ or eval/).

* Objects are rigid unions of 1-3 boxes with a procedural solid texture
  (colour waves, spots, optional checker). An object "CAD model" is a small
  JSON-serialisable spec; `render_template` renders it exactly like an
  onboarding renderer would (gray background, fixed head-light shading).
* Observations ("real" images) differ from templates the way real photos differ
  from CAD renderings: unknown directional lighting with specularities, a shifted
  material colour response, cluttered textured background (including patches
  with object-like texture), occluders in front of the object, 2x2 supersampled
  edges, blur, sensor noise and 8-bit quantisation.
* `correspondence_gt` gives the ground-truth template-to-observation flow and
  visibility used for training a correspondence network.

All randomness comes from explicit numpy Generators, so every split is a pure
function of its seed.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # cv2 is only used for a fast Gaussian blur; fall back to numpy if absent.
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

IMAGE_SIZE = 96
FOCAL = 120.0
TEMPLATE_BACKGROUND = 0.5


def intrinsics(size: int = IMAGE_SIZE, focal: float = FOCAL) -> np.ndarray:
    c = (size - 1) / 2.0
    return np.array([[focal, 0.0, c], [0.0, focal, c], [0.0, 0.0, 1.0]], dtype=np.float64)


# ----------------------------------------------------------------------------
# Rotations / poses
# ----------------------------------------------------------------------------

def rodrigues(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    theta = float(np.linalg.norm(vec))
    if theta < 1e-12:
        return np.eye(3)
    k = vec / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * (kx @ kx)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def random_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def sample_object_pose(rng: np.random.Generator) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = random_rotation(rng)
    T[:3, 3] = [rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(2.7, 3.5)]
    return T


def perturb_pose(
    T: np.ndarray,
    rng: np.random.Generator,
    angle_deg: float,
    trans_sigma: Sequence[float] = (0.03, 0.03, 0.10),
) -> np.ndarray:
    """Rotate about the object centre by `angle_deg` around a random axis and
    add Gaussian translation noise (camera frame)."""
    out = np.array(T, dtype=np.float64, copy=True)
    Rd = rodrigues(random_unit(rng) * math.radians(angle_deg))
    out[:3, :3] = Rd @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + rng.normal(0.0, 1.0, 3) * np.asarray(trans_sigma)
    return out


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ----------------------------------------------------------------------------
# Objects
# ----------------------------------------------------------------------------

@dataclass
class PreparedObject:
    box_lo: np.ndarray  # (B,3)
    box_hi: np.ndarray  # (B,3)
    base: np.ndarray  # (3,)
    wave_k: np.ndarray  # (M,3)
    wave_phase: np.ndarray  # (M,)
    wave_amp: np.ndarray  # (M,3)
    spot_c: np.ndarray  # (Q,3)
    spot_r: np.ndarray  # (Q,)
    spot_col: np.ndarray  # (Q,3)
    checker: np.ndarray  # (5,) scale, strength, r, g, b  (strength 0 = none)


def _boxes_from_spec(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    boxes = np.asarray(spec["boxes"], dtype=np.float64).reshape(-1, 6)
    return boxes[:, :3] - boxes[:, 3:], boxes[:, :3] + boxes[:, 3:]


def prepare_object(spec: dict) -> PreparedObject:
    lo, hi = _boxes_from_spec(spec)
    waves = np.asarray(spec["waves"], dtype=np.float64).reshape(-1, 7)
    spots = np.asarray(spec["spots"], dtype=np.float64).reshape(-1, 7)
    return PreparedObject(
        box_lo=lo,
        box_hi=hi,
        base=np.asarray(spec["base"], dtype=np.float64),
        wave_k=waves[:, :3],
        wave_phase=waves[:, 3],
        wave_amp=waves[:, 4:7],
        spot_c=spots[:, :3],
        spot_r=spots[:, 3],
        spot_col=spots[:, 4:7],
        checker=np.asarray(spec.get("checker", [0.2, 0.0, 0, 0, 0]), dtype=np.float64),
    )


def _as_prepared(obj) -> PreparedObject:
    return obj if isinstance(obj, PreparedObject) else prepare_object(obj)


def _sample_union_surface(lo: np.ndarray, hi: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform samples on the outer surface of a union of boxes."""
    faces = []  # (box, axis, side, area)
    for b in range(lo.shape[0]):
        size = hi[b] - lo[b]
        for axis in range(3):
            o = [a for a in range(3) if a != axis]
            area = size[o[0]] * size[o[1]]
            faces.append((b, axis, 0, area))
            faces.append((b, axis, 1, area))
    areas = np.array([f[3] for f in faces])
    probs = areas / areas.sum()
    table = np.array([(f[0], f[1], f[2]) for f in faces], dtype=np.int64)
    out = []
    total = 0
    tries = 0
    while total < n and tries < 50:
        tries += 1
        m = max(4 * n, 256)
        idx = rng.choice(len(faces), size=m, p=probs)
        u = rng.uniform(0.0, 1.0, size=(m, 3))
        b, axis, side = table[idx, 0], table[idx, 1], table[idx, 2]
        pts = lo[b] + u * (hi[b] - lo[b])
        rows = np.arange(m)
        pts[rows, axis] = np.where(side == 1, hi[b, axis], lo[b, axis])
        # Drop points strictly inside another box (internal faces of the union).
        eps = 1e-6
        inside_any = np.zeros(m, dtype=bool)
        for b in range(lo.shape[0]):
            inside_any |= np.all((pts > lo[b] + eps) & (pts < hi[b] - eps), axis=1)
        keep = pts[~inside_any]
        out.append(keep)
        total += len(keep)
    pts = np.concatenate(out, axis=0)[:n]
    return pts


def random_object(rng: np.random.Generator) -> dict:
    nb = int(rng.choice([1, 2, 3], p=[0.3, 0.4, 0.3]))
    centers = [np.zeros(3)]
    halves = [rng.uniform(0.15, 0.45, 3)]
    for _ in range(nb - 1):
        p = int(rng.integers(len(centers)))
        pc, ph = centers[p], halves[p]
        axis = int(rng.integers(3))
        sign = float(rng.choice([-1.0, 1.0]))
        h = rng.uniform(0.08, 0.30, 3)
        c = pc.copy()
        c[axis] += sign * (ph[axis] + h[axis] * rng.uniform(0.3, 0.9))
        for a in range(3):
            if a != axis:
                c[a] += rng.uniform(-1.0, 1.0) * max(ph[a] - 0.5 * h[a], 0.0) * 0.8
        centers.append(c)
        halves.append(h)
    C = np.array(centers)
    H = np.array(halves)
    lo = (C - H).min(axis=0)
    hi = (C + H).max(axis=0)
    mid = (lo + hi) / 2.0
    diag = float(np.linalg.norm(hi - lo))
    scale = rng.uniform(0.95, 1.35) / diag
    C = (C - mid) * scale
    H = H * scale

    base = rng.uniform(0.15, 0.85, 3)
    waves = []
    for _ in range(5):
        k = random_unit(rng) * rng.uniform(4.0, 16.0)
        waves.append([*k, rng.uniform(0, 2 * math.pi), *rng.normal(0.0, 0.16, 3)])
    q = int(rng.integers(15, 40))
    spot_c = _sample_union_surface(C - H, C + H, q, rng)
    spots = []
    for j in range(len(spot_c)):
        spots.append([*spot_c[j], rng.uniform(0.03, 0.12), *rng.uniform(0.0, 1.0, 3)])
    if rng.uniform() < 0.3:
        checker = [rng.uniform(0.10, 0.25), rng.uniform(0.10, 0.30), *rng.uniform(0.3, 1.0, 3)]
    else:
        checker = [0.2, 0.0, 0.0, 0.0, 0.0]
    return {
        "boxes": np.concatenate([C, H], axis=1).round(6).tolist(),
        "base": base.round(6).tolist(),
        "waves": np.asarray(waves).round(6).tolist(),
        "spots": np.asarray(spots).round(6).tolist(),
        "checker": np.asarray(checker).round(6).tolist(),
    }


def object_surface_points(spec: dict, n: int = 1000, seed: int = 0) -> np.ndarray:
    lo, hi = _boxes_from_spec(spec)
    return _sample_union_surface(lo, hi, n, np.random.default_rng(seed))


def albedo(obj, p: np.ndarray) -> np.ndarray:
    """Solid texture colour at object-frame points p (N,3)."""
    o = _as_prepared(obj)
    n = p.shape[0]
    col = np.repeat(o.base[None, :], n, axis=0)
    if o.wave_k.size:
        col = col + np.sin(p @ o.wave_k.T + o.wave_phase[None, :]) @ o.wave_amp
    if o.checker[1] > 0:
        c = (np.floor(p / o.checker[0]).sum(axis=1) % 2) - 0.5
        col = col + o.checker[1] * c[:, None] * o.checker[2:5][None, :]
    for j in range(o.spot_c.shape[0]):
        d = np.linalg.norm(p - o.spot_c[j][None, :], axis=1)
        r = o.spot_r[j]
        w = np.clip((r - d) / (0.25 * r), 0.0, 1.0)[:, None]
        if w.any():
            col = col * (1.0 - w) + w * o.spot_col[j][None, :]
    return np.clip(col, 0.0, 1.0)


# ----------------------------------------------------------------------------
# Ray casting
# ----------------------------------------------------------------------------

def _pixel_rays(K: np.ndarray, size: int, supersample: int = 1) -> np.ndarray:
    s = supersample
    S = size * s
    fx, fy = K[0, 0] * s, K[1, 1] * s
    cx, cy = (K[0, 2] + 0.5) * s - 0.5, (K[1, 2] + 0.5) * s - 0.5
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float64)
    return np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1).reshape(-1, 3)


def raycast(obj, T: np.ndarray, K: np.ndarray, size: int = IMAGE_SIZE, supersample: int = 1) -> Dict[str, np.ndarray]:
    """Exact ray casting of a union of boxes. Returns per-pixel mask, camera
    depth (z), object-frame surface point and object-frame normal."""
    o = _as_prepared(obj)
    S = size * supersample
    d_cam = _pixel_rays(K, size, supersample)
    R = np.asarray(T[:3, :3], dtype=np.float64)
    t = np.asarray(T[:3, 3], dtype=np.float64)
    origin = -R.T @ t
    d = d_cam @ R  # rows are R^T d_cam
    d_safe = np.where(np.abs(d) < 1e-12, 1e-12, d)
    inv = 1.0 / d_safe
    n = d.shape[0]
    best_t = np.full(n, np.inf)
    best_axis = np.zeros(n, dtype=np.int64)
    for b in range(o.box_lo.shape[0]):
        t1 = (o.box_lo[b] - origin)[None, :] * inv
        t2 = (o.box_hi[b] - origin)[None, :] * inv
        tn = np.minimum(t1, t2)
        tf = np.maximum(t1, t2)
        tmin = tn.max(axis=1)
        tmax = tf.min(axis=1)
        hit = (tmax >= tmin) & (tmin > 1e-6)
        closer = hit & (tmin < best_t)
        if closer.any():
            best_t[closer] = tmin[closer]
            best_axis[closer] = tn.argmax(axis=1)[closer]
    mask = np.isfinite(best_t)
    depth = np.where(mask, best_t, 0.0)
    pts = np.zeros((n, 3))
    nrm = np.zeros((n, 3))
    if mask.any():
        idx = np.nonzero(mask)[0]
        pts[idx] = origin[None, :] + best_t[idx, None] * d[idx]
        ax = best_axis[idx]
        nrm[idx, ax] = -np.sign(d[idx, ax])
    return {
        "mask": mask.reshape(S, S),
        "depth": depth.reshape(S, S),
        "xyz": pts.reshape(S, S, 3),
        "normal": nrm.reshape(S, S, 3),
        "rays": d_cam.reshape(S, S, 3),
    }


def render_template(obj, T: np.ndarray, K: np.ndarray, size: int = IMAGE_SIZE) -> Dict[str, np.ndarray]:
    """Onboarding-style RGB-D template: gray background, fixed head-light."""
    o = _as_prepared(obj)
    rc = raycast(o, T, K, size)
    mask = rc["mask"]
    rgb = np.full((size, size, 3), TEMPLATE_BACKGROUND, dtype=np.float64)
    if mask.any():
        p = rc["xyz"][mask]
        n_cam = rc["normal"][mask] @ np.asarray(T[:3, :3]).T
        shade = 0.6 + 0.4 * np.clip(-n_cam[:, 2], 0.0, 1.0)
        rgb[mask] = albedo(o, p) * shade[:, None]
    return {
        "rgb": rgb.astype(np.float32),
        "depth": rc["depth"].astype(np.float32),
        "mask": mask,
        "xyz": rc["xyz"].astype(np.float32),
    }


# ----------------------------------------------------------------------------
# Observation synthesis
# ----------------------------------------------------------------------------

def _shape_mask(rng: np.random.Generator, S: int, center: np.ndarray, radius: float) -> np.ndarray:
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float64)
    x = xs - center[0]
    y = ys - center[1]
    ang = rng.uniform(0, math.pi)
    ca, sa = math.cos(ang), math.sin(ang)
    xr = ca * x + sa * y
    yr = -sa * x + ca * y
    a = radius * rng.uniform(0.6, 1.4)
    b = radius * rng.uniform(0.35, 1.0)
    kind = int(rng.integers(3))
    if kind == 0:  # ellipse
        return (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
    if kind == 1:  # rotated rectangle
        return (np.abs(xr) <= a) & (np.abs(yr) <= b)
    # triangle-ish polygon: half-plane intersection
    m = np.ones((S, S), dtype=bool)
    for k in range(3):
        th = ang + k * 2 * math.pi / 3 + rng.uniform(-0.3, 0.3)
        m &= (math.cos(th) * x + math.sin(th) * y) <= a * 0.6
    return m


def _shape_fill(rng: np.random.Generator, S: int, mask: np.ndarray, distractor: Optional[PreparedObject]) -> np.ndarray:
    """Colour for the pixels of a clutter shape (flat, waves or object-like texture)."""
    ys, xs = np.nonzero(mask)
    kind = rng.uniform()
    if distractor is not None and kind < 0.35:
        # Object-like texture on a random plane: hard negatives for matching.
        s = rng.uniform(0.008, 0.02)
        R = random_rotation(rng)
        pts = np.stack([(xs - S / 2) * s, (ys - S / 2) * s, np.zeros_like(xs, dtype=np.float64)], axis=1) @ R.T
        return albedo(distractor, pts) * rng.uniform(0.6, 1.1)
    col = rng.uniform(0.0, 1.0, 3)
    if kind < 0.7:
        f = rng.uniform(0.05, 0.4)
        th = rng.uniform(0, 2 * math.pi)
        wave = np.sin(f * (math.cos(th) * xs + math.sin(th) * ys) + rng.uniform(0, 2 * math.pi))
        amp = rng.normal(0.0, 0.2, 3)
        return np.clip(col[None, :] + wave[:, None] * amp[None, :], 0.0, 1.0)
    return np.repeat(col[None, :], len(xs), axis=0)


def render_background(rng: np.random.Generator, S: int, distractor: Optional[PreparedObject]) -> np.ndarray:
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float64) / S
    c0 = rng.uniform(0.1, 0.9, 3)
    c1 = rng.uniform(0.1, 0.9, 3)
    a, b = rng.normal(size=2)
    g = a * xs + b * ys
    g = (g - g.min()) / (g.max() - g.min() + 1e-9)
    img = c0[None, None, :] * (1 - g[..., None]) + c1[None, None, :] * g[..., None]
    for _ in range(int(rng.integers(8, 17))):
        center = rng.uniform(0, S, 2)
        m = _shape_mask(rng, S, center, rng.uniform(0.05, 0.35) * S)
        if m.any():
            img[m] = _shape_fill(rng, S, m, distractor)
    return img


def _shadowed(o: PreparedObject, p: np.ndarray, n_obj: np.ndarray, light_obj: np.ndarray) -> np.ndarray:
    """Self-shadowing: is the segment from surface point p (object frame) to the
    light position blocked by any box of the union?"""
    origin = p + 1e-4 * n_obj
    d = light_obj[None, :] - origin
    d_safe = np.where(np.abs(d) < 1e-12, 1e-12, d)
    inv = 1.0 / d_safe
    blocked = np.zeros(p.shape[0], dtype=bool)
    for b in range(o.box_lo.shape[0]):
        t1 = (o.box_lo[b][None, :] - origin) * inv
        t2 = (o.box_hi[b][None, :] - origin) * inv
        tmin = np.minimum(t1, t2).max(axis=1)
        tmax = np.maximum(t1, t2).min(axis=1)
        blocked |= (tmax >= np.maximum(tmin, 1e-6)) & (tmin < 1.0) & (tmax > 1e-6)
    return blocked


@dataclass
class Observation:
    rgb: np.ndarray  # (S,S,3) uint8
    depth: np.ndarray  # (S,S) float32 camera z of the object (0 = background); GT only
    xyz: np.ndarray  # (S,S,3) object-frame points at pixel centres; GT only
    visible: np.ndarray  # (S,S) bool object pixels not covered by occluders; GT only
    occlusion_fraction: float


def render_observation(
    obj,
    T: np.ndarray,
    K: np.ndarray,
    rng: np.random.Generator,
    size: int = IMAGE_SIZE,
    distractor=None,
    occluder_prob: float = 0.7,
) -> Observation:
    o = _as_prepared(obj)
    dis = _as_prepared(distractor) if distractor is not None else None
    ss = 2
    S2 = size * ss
    img = render_background(rng, S2, dis)

    rc2 = raycast(o, T, K, size, ss)
    m2 = rc2["mask"]
    if m2.any():
        p = rc2["xyz"][m2]
        alb = albedo(o, p)
        gains = rng.uniform(0.8, 1.2, 3)
        gamma = rng.uniform(0.8, 1.25)
        alb = np.clip(alb * gains[None, :], 0.0, 1.0) ** gamma
        R = np.asarray(T[:3, :3])
        t = np.asarray(T[:3, 3])
        n_cam = rc2["normal"][m2] @ R.T
        X = p @ R.T + t[None, :]  # camera-frame surface points
        # Point light on the camera side at a finite distance: direction and
        # intensity vary across the object (1/d^2 fall-off).
        ldir = np.array([rng.normal(0, 0.6), rng.normal(0, 0.6), -rng.uniform(0.4, 1.0)])
        ldir /= np.linalg.norm(ldir)
        ldist = rng.uniform(1.5, 4.0)
        L = t + ldir * ldist
        to_l = L[None, :] - X
        dl = np.linalg.norm(to_l, axis=1, keepdims=True)
        l = to_l / dl
        falloff = (ldist / dl[:, 0]) ** 2
        v = -rc2["rays"][m2]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        h = l + v
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        lit = ~_shadowed(o, p, rc2["normal"][m2], (L - t) @ R)
        diff = np.clip(np.sum(n_cam * l, axis=1), 0.0, 1.0) * falloff * lit
        ambient = rng.uniform(0.2, 0.6)
        strength = rng.uniform(0.9, 1.3)
        ks = rng.uniform(0.0, 0.35)
        shin = rng.uniform(8.0, 64.0)
        spec = ks * np.clip(np.sum(n_cam * h, axis=1), 0.0, 1.0) ** shin * lit
        col = alb * (ambient + (1 - ambient) * strength * diff)[:, None] + spec[:, None]
        img[m2] = col

    occ2 = np.zeros((S2, S2), dtype=bool)
    if m2.any() and rng.uniform() < occluder_prob:
        ys, xs = np.nonzero(m2)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        ext = max(x1 - x0, y1 - y0)
        for _ in range(int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))):
            center = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
            m = _shape_mask(rng, S2, center, rng.uniform(0.18, 0.45) * ext)
            if m.any():
                img[m] = _shape_fill(rng, S2, m, dis)
                occ2 |= m

    img = img.reshape(size, ss, size, ss, 3).mean(axis=(1, 3))
    occ1 = occ2.reshape(size, ss, size, ss).mean(axis=(1, 3)) > 0.5
    img = img * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05)
    sigma = rng.uniform(0.0, 0.9)
    if sigma > 0.2:
        if cv2 is not None:
            img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma).astype(np.float64)
        else:  # pragma: no cover
            r = int(math.ceil(3 * sigma))
            k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
            k /= k.sum()
            img = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, img)
            img = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, img)
    img = img + rng.normal(0.0, rng.uniform(0.004, 0.025), img.shape)
    rgb8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)

    rc1 = raycast(o, T, K, size)
    visible = rc1["mask"] & ~occ1
    obj_px = int(rc1["mask"].sum())
    occ_frac = float(1.0 - visible.sum() / obj_px) if obj_px else 1.0
    return Observation(
        rgb=rgb8,
        depth=rc1["depth"].astype(np.float32),
        xyz=rc1["xyz"].astype(np.float32),
        visible=visible,
        occlusion_fraction=occ_frac,
    )


def correspondence_gt(template: Dict[str, np.ndarray], T_obs: np.ndarray, K: np.ndarray, obs: Observation, tol: float = 0.06):
    """Ground-truth flow (template pixel -> observation pixel) and visibility."""
    S = template["mask"].shape[0]
    flow = np.zeros((S, S, 2), dtype=np.float32)
    vis = np.zeros((S, S), dtype=np.float32)
    ys, xs = np.nonzero(template["mask"])
    if len(xs) == 0:
        return flow, vis
    p = template["xyz"][ys, xs].astype(np.float64)
    Xc = p @ np.asarray(T_obs[:3, :3]).T + np.asarray(T_obs[:3, 3])[None, :]
    z = Xc[:, 2]
    u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    flow[ys, xs, 0] = (u - xs).astype(np.float32)
    flow[ys, xs, 1] = (v - ys).astype(np.float32)
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    ok = (z > 0) & (ui >= 0) & (ui < S) & (vi >= 0) & (vi < S)
    idx = np.nonzero(ok)[0]
    good = obs.visible[vi[idx], ui[idx]] & (np.linalg.norm(obs.xyz[vi[idx], ui[idx]] - p[idx], axis=1) < tol)
    vis[ys[idx[good]], xs[idx[good]]] = 1.0
    return flow, vis


# ----------------------------------------------------------------------------
# Instance generation (shared by the public validation split and training)
# ----------------------------------------------------------------------------

REFINE_ANGLE_RANGE = (5.0, 35.0)
MULTI_HYP_GOOD_RANGE = (5.0, 30.0)
MULTI_HYP_DISTRACTORS = 4
COARSE_TRANS_SIGMA = (0.03, 0.03, 0.10)
TRAIN_ANGLE_RANGE = (0.0, 40.0)


def make_objects(seed, count: int) -> List[dict]:
    return [random_object(np.random.default_rng([*np.atleast_1d(seed).tolist(), k])) for k in range(count)]


def make_split(seed, n_objects: int, n_refine: int, n_multi: int, n_model_points: int = 1000) -> Dict[str, np.ndarray]:
    """A pose-refinement split: inputs, ground truth and evaluation geometry.

    Refinement instances: one coarse pose with a rotation error drawn
    uniformly from REFINE_ANGLE_RANGE (+ translation noise).
    Multi-hypothesis instances: five coarse poses in random order - one with a
    rotation error from MULTI_HYP_GOOD_RANGE and MULTI_HYP_DISTRACTORS with
    uniformly random rotations (wrong retrievals); all five share the same
    translation-noise model, so nothing but the image tells them apart.
    """
    seed = list(np.atleast_1d(seed).tolist())
    objects = make_objects(seed + [1], n_objects)
    prepared = [prepare_object(o) for o in objects]
    K = intrinsics()
    rng = np.random.default_rng(seed + [2])
    out: Dict[str, list] = {k: [] for k in (
        "ref_target_rgb", "ref_init_pose", "ref_gt_pose", "ref_object", "ref_occlusion",
        "mh_target_rgb", "mh_init_poses", "mh_gt_pose", "mh_object", "mh_occlusion")}
    for i in range(n_refine):
        ob = int(i % n_objects)
        gt = sample_object_pose(rng)
        init = perturb_pose(gt, rng, rng.uniform(*REFINE_ANGLE_RANGE))
        dis = prepared[int(rng.integers(n_objects))]
        obs = render_observation(prepared[ob], gt, K, rng, distractor=dis)
        out["ref_target_rgb"].append(obs.rgb)
        out["ref_init_pose"].append(init)
        out["ref_gt_pose"].append(gt)
        out["ref_object"].append(ob)
        out["ref_occlusion"].append(obs.occlusion_fraction)
    for i in range(n_multi):
        ob = int(rng.integers(n_objects))
        gt = sample_object_pose(rng)
        hyps = [perturb_pose(gt, rng, rng.uniform(*MULTI_HYP_GOOD_RANGE), COARSE_TRANS_SIGMA)]
        for _ in range(MULTI_HYP_DISTRACTORS):
            wrong = np.eye(4)
            wrong[:3, :3] = random_rotation(rng)
            wrong[:3, 3] = gt[:3, 3] + rng.normal(0.0, 1.0, 3) * np.asarray(COARSE_TRANS_SIGMA)
            hyps.append(wrong)
        order = rng.permutation(len(hyps))
        hyps = [hyps[j] for j in order]
        dis = prepared[int(rng.integers(n_objects))]
        obs = render_observation(prepared[ob], gt, K, rng, distractor=dis)
        out["mh_target_rgb"].append(obs.rgb)
        out["mh_init_poses"].append(np.stack(hyps))
        out["mh_gt_pose"].append(gt)
        out["mh_object"].append(ob)
        out["mh_occlusion"].append(obs.occlusion_fraction)
    arrays: Dict[str, np.ndarray] = {}
    for k, v in out.items():
        a = np.asarray(v)
        if k.endswith("rgb"):
            a = a.astype(np.uint8)
        elif k.endswith("object"):
            a = a.astype(np.int32)
        else:
            a = a.astype(np.float64)
        arrays[k] = a
    arrays["K"] = K
    arrays["objects_json"] = np.array(json.dumps(objects))
    pts = np.stack([object_surface_points(o, n_model_points, seed=k) for k, o in enumerate(objects)])
    arrays["model_points"] = pts.astype(np.float64)
    diam = []
    for k in range(pts.shape[0]):
        d = np.linalg.norm(pts[k][:, None, :] - pts[k][None, :, :], axis=-1)
        diam.append(float(d.max()))
    arrays["diameters"] = np.asarray(diam, dtype=np.float64)
    return arrays


INPUT_KEYS = ("K", "objects_json", "ref_target_rgb", "ref_init_pose", "ref_object",
              "mh_target_rgb", "mh_init_poses", "mh_object")


def load_objects(npz) -> List[dict]:
    return json.loads(str(npz["objects_json"]))


# ----------------------------------------------------------------------------
# Training pairs (template at a perturbed pose, observation at the true pose)
# ----------------------------------------------------------------------------

TRAIN_OBJECT_SEED = 20240611
TRAIN_PAIR_SEED = 777
PAIRS_PER_OBJECT = 20


def make_training_pair(index: int, pairs_per_object: int = PAIRS_PER_OBJECT) -> Dict[str, np.ndarray]:
    """Training pair `index` (deterministic). Pair i uses training object
    i // pairs_per_object, so a smaller pair budget is a prefix of a larger one."""
    obj = prepare_object(random_object(np.random.default_rng([TRAIN_OBJECT_SEED, index // pairs_per_object])))
    rng = np.random.default_rng([TRAIN_PAIR_SEED, index])
    dis = prepare_object(random_object(np.random.default_rng([TRAIN_OBJECT_SEED, 10_000_000 + index])))
    K = intrinsics()
    gt = sample_object_pose(rng)
    init = perturb_pose(gt, rng, rng.uniform(*TRAIN_ANGLE_RANGE))
    tmpl = render_template(obj, init, K)
    obs = render_observation(obj, gt, K, rng, distractor=dis)
    flow, vis = correspondence_gt(tmpl, gt, K, obs)
    return {
        "template_rgb": np.clip(np.rint(tmpl["rgb"] * 255), 0, 255).astype(np.uint8),
        "template_depth": tmpl["depth"].astype(np.float16),
        "template_mask": tmpl["mask"].astype(np.uint8),
        "target_rgb": obs.rgb,
        "flow": flow.astype(np.float16),
        "visibility": vis.astype(np.uint8),
    }


def _pair_worker(args):
    start, stop = args
    pairs = [make_training_pair(i) for i in range(start, stop)]
    return {k: np.stack([p[k] for p in pairs]) for k in pairs[0]}


def available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:  # pragma: no cover
        return max(1, os.cpu_count() or 1)


SHARD_SIZE = 2000


def training_shard_path(cache_dir: Path, shard: int) -> Path:
    return Path(cache_dir) / f"train_pairs_s{SHARD_SIZE}_{shard:04d}.npz"


def ensure_training_shards(cache_dir: Path, n_pairs: int, workers: Optional[int] = None) -> List[Path]:
    """Generate (or reuse) the shards that hold training pairs [0, n_pairs)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_shards = int(math.ceil(n_pairs / SHARD_SIZE))
    paths = []
    workers = workers or available_cpus()
    for s in range(n_shards):
        path = training_shard_path(cache_dir, s)
        paths.append(path)
        if path.exists():
            continue
        start, stop = s * SHARD_SIZE, (s + 1) * SHARD_SIZE
        chunks = [(a, min(a + 50, stop)) for a in range(start, stop, 50)]
        if workers > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(workers) as pool:
                parts = pool.map(_pair_worker, chunks)
        else:
            parts = [_pair_worker(c) for c in chunks]
        packed = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **packed)
        os.replace(tmp, path)
        print(json.dumps({"shard": s, "pairs": [start, stop], "path": str(path)}), flush=True)
    return paths
