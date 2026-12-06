from __future__ import annotations

from typing import Any

import numpy as np

from .court_model import BOUNDARY_NAMES
from .homography import apply_homography
from .uncertainty import boundary_samples


# Elevation sine and away from camera ground direction of the viewing ray at court points from the local foreshortening of H
def ray_elevation(H_court2img: np.ndarray, pts_xy: np.ndarray, eps_m: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    pts = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))
    dx, dy = np.array([eps_m, 0.0]), np.array([0.0, eps_m])
    jx = (apply_homography(H_court2img, pts + dx) - apply_homography(H_court2img, pts - dx)) / (2 * eps_m)
    jy = (apply_homography(H_court2img, pts + dy) - apply_homography(H_court2img, pts - dy)) / (2 * eps_m)
    J = np.stack([jx, jy], axis=2)
    _, S, Vt = np.linalg.svd(J)
    v = Vt[:, 1, :]
    up = np.einsum("nij,nj->ni", J, v)[:, 1] > 0
    v[up] = -v[up]
    return S[:, 1] / S[:, 0], v


# Court shift of a ball center at height h when it is mapped through the ground plane H and of the lowest blob pixel
def ball_height_shift(H_court2img: np.ndarray, pts_xy: np.ndarray, h_m: float = 0.033) -> dict[str, np.ndarray]:
    s, v = ray_elevation(H_court2img, pts_xy)
    s = np.clip(s, 1e-6, 1.0)
    c = np.sqrt(1.0 - s * s)
    theta = np.arcsin(s)
    return {
        "elevation_deg": np.degrees(theta),
        "center_m": (h_m * c / s)[:, None] * v,
        "bottom_m": (-h_m * np.tan(theta / 2))[:, None] * v,
    }


# Focal length candidates in pixels from the orthogonality and equal norm constraints with NaN for no real solution
def focal_candidates(H_court2img: np.ndarray, size: tuple[int, int]) -> tuple[float, float]:
    T = np.array([[1.0, 0.0, -size[0] / 2], [0.0, 1.0, -size[1] / 2], [0.0, 0.0, 1.0]])
    g = T @ np.asarray(H_court2img, dtype=np.float64)
    g1, g2 = g[:, 0], g[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_orth = -(g1[0] * g2[0] + g1[1] * g2[1]) / (g1[2] * g2[2])
        f_eq = (g2[0] ** 2 + g2[1] ** 2 - g1[0] ** 2 - g1[1] ** 2) / (g1[2] ** 2 - g2[2] ** 2)
    return tuple(float(np.sqrt(f)) if np.isfinite(f) and f > 0 else float("nan") for f in (f_orth, f_eq))


# Per boundary line mean perpendicular shift in cm of the ball center and of the lowest blob pixel and the mean elevation
def boundary_shift_cm(H_court2img: np.ndarray, spacing_m: float = 0.25, h_m: float = 0.033) -> dict[str, dict[str, Any]]:
    pts, idx, nrm = boundary_samples(spacing_m)
    sh = ball_height_shift(H_court2img, pts, h_m)
    pc = np.abs((sh["center_m"] * nrm).sum(axis=1)) * 100.0
    pb = np.abs((sh["bottom_m"] * nrm).sum(axis=1)) * 100.0
    out = {}
    for i, name in enumerate(BOUNDARY_NAMES):
        m = idx == i
        out[name] = {"center_perp_mean": float(pc[m].mean()), "center_perp_max": float(pc[m].max()),
                     "bottom_perp_mean": float(pb[m].mean()), "elevation_deg": float(sh["elevation_deg"][m].mean())}
    return out
