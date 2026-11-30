from __future__ import annotations

import numpy as np


# Raised when the correspondences cannot determine a homography
class DegenerateConfigurationError(ValueError):
    pass


# Validates and converts input to a finite N by 2 float64 array
def _as_points(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"expected N by 2 points but got shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("points contain NaN or inf")
    return p


# Hartley normalization moving the centroid to the origin with mean distance root 2 and returning the points and T
def hartley_normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _as_points(pts)
    centroid = p.mean(axis=0)
    mean_dist = np.linalg.norm(p - centroid, axis=1).mean()
    if mean_dist < 1e-12:
        raise DegenerateConfigurationError("all points coincide")
    s = np.sqrt(2.0) / mean_dist
    T = np.array([[s, 0.0, -s * centroid[0]], [0.0, s, -s * centroid[1]], [0.0, 0.0, 1.0]])
    return (p - centroid) * s, T


# Builds the 2N by 9 DLT system A h = 0 for dst ~ H src
def _dlt_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    n = src.shape[0]
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    zero, one = np.zeros(n), np.ones(n)
    rows_u = np.stack([-x, -y, -one, zero, zero, zero, u * x, u * y, u], axis=1)
    rows_v = np.stack([zero, zero, zero, -x, -y, -one, v * x, v * y, v], axis=1)
    A = np.empty((2 * n, 9))
    A[0::2], A[1::2] = rows_u, rows_v
    return A


# Normalized DLT estimating H with dst ~ H src from at least 4 points by SVD and scaled so its last entry is 1
def dlt_homography(src: np.ndarray, dst: np.ndarray, normalize: bool = True) -> np.ndarray:
    src, dst = _as_points(src), _as_points(dst)
    if src.shape != dst.shape:
        raise ValueError(f"src and dst shapes differ {src.shape} vs {dst.shape}")
    if src.shape[0] < 4:
        raise DegenerateConfigurationError(f"need at least 4 correspondences but got {src.shape[0]}")

    if normalize:
        src_n, T_src = hartley_normalize(src)
        dst_n, T_dst = hartley_normalize(dst)
    else:
        src_n, T_src, dst_n, T_dst = src, np.eye(3), dst, np.eye(3)

    A = _dlt_matrix(src_n, dst_n)
    _, sv, Vt = np.linalg.svd(A)
    if sv[7] < 1e-10 * sv[0]:
        raise DegenerateConfigurationError("correspondences are degenerate such as 3 collinear points")
    Hn = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ Hn @ T_src
    if abs(H[2, 2]) < 1e-12 * np.abs(H).max():
        raise DegenerateConfigurationError("cannot scale H since its last entry is near zero")
    return H / H[2, 2]


# Maps N by 2 points through H
def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = _as_points(pts)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, dtype=np.float64).T
    return q[:, :2] / q[:, 2:3]


# Returns the inverse homography scaled so its last entry is 1
def invert_homography(H: np.ndarray) -> np.ndarray:
    Hi = np.linalg.inv(np.asarray(H, dtype=np.float64))
    return Hi / Hi[2, 2]


# Returns the per point distance between H applied to src and dst
def reprojection_errors(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.norm(apply_homography(H, src) - _as_points(dst), axis=1)
