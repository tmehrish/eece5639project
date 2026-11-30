from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import get
from .line_detect import Line


# Candidate keypoint from one baseline family line and one sideline family line
@dataclass
class Keypoint:
    uv: np.ndarray
    uv_lines: np.ndarray
    base_idx: int
    side_idx: int
    support: int
    harris_dist: float
    refined: bool


# Intersects two lines with the homogeneous cross product or returns None when they are parallel
def intersect(l1: Line, l2: Line) -> np.ndarray | None:
    p = np.cross(l1.abc, l2.abc)
    if abs(p[2]) < 1e-12:
        return None
    return p[:2] / p[2]


# Counts mask pixels near a point that lie on one line and off the other for each line and returns the smaller count
def mask_support(mask: np.ndarray, p: np.ndarray, radius: float, l1: Line, l2: Line, band: float) -> int:
    h, w = mask.shape
    r = int(np.ceil(radius))
    x0, y0 = int(round(p[0])), int(round(p[1]))
    xa, xb, ya, yb = max(0, x0 - r), min(w, x0 + r + 1), max(0, y0 - r), min(h, y0 + r + 1)
    if xa >= xb or ya >= yb:
        return 0
    yy, xx = np.mgrid[ya:yb, xa:xb]
    on = (mask[ya:yb, xa:xb] > 0) & ((xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= radius ** 2)
    pts = np.c_[xx[on], yy[on]].astype(np.float64)
    if len(pts) == 0:
        return 0
    d1, d2 = np.abs(l1.distance(pts)), np.abs(l2.distance(pts))
    n1 = int(np.count_nonzero((d1 <= band) & (d2 > band)))
    n2 = int(np.count_nonzero((d2 <= band) & (d1 > band)))
    return min(n1, n2)


# Harris corners on the mask as an N by 2 array
def harris_corners(mask: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    k = get(cfg, "kp")
    c = cv2.goodFeaturesToTrack(mask, maxCorners=int(k["harris_max_corners"]), qualityLevel=k["harris_quality"],
                                minDistance=k["harris_min_distance"], blockSize=int(k["harris_block"]),
                                useHarrisDetector=True, k=k["harris_k"])
    return np.zeros((0, 2)) if c is None else c[:, 0, :].astype(np.float64)


# Intersects every baseline family line with every sideline family line and keeps supported points
def candidate_keypoints(lines: list[Line], mask: np.ndarray, cfg: dict[str, Any]) -> tuple[list[Keypoint], np.ndarray]:
    k = get(cfg, "kp")
    h, w = mask.shape
    m = k["border_margin_px"]
    corners = harris_corners(mask, cfg)
    mask_f = mask.astype(np.float32)
    win = int(k["subpix_win"])
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    band = float(get(cfg, "lines.refine_band_px"))
    out = []
    for i, lb in enumerate(lines):
        if lb.family != "baseline":
            continue
        for j, ls in enumerate(lines):
            if ls.family != "sideline":
                continue
            p = intersect(lb, ls)
            if p is None or not (-m <= p[0] <= w - 1 + m and -m <= p[1] <= h - 1 + m):
                continue
            sup = mask_support(mask, p, k["support_radius_px"], lb, ls, band)
            if sup < k["min_mask_support"]:
                continue
            dist = float(np.min(np.linalg.norm(corners - p, axis=1))) if len(corners) else float("inf")
            uv, refined = p.copy(), False
            if k["subpix_refine"] and dist < k["harris_snap_px"] and win <= p[0] < w - win and win <= p[1] < h - win:
                q = cv2.cornerSubPix(mask_f, p.reshape(1, 1, 2).astype(np.float32), (win, win), (-1, -1), crit)
                uv, refined = q.reshape(2).astype(np.float64), True
            out.append(Keypoint(uv, p, i, j, sup, dist, refined))
    return out, corners


# Draws candidate keypoints and Harris corners on top of an image
def draw_keypoints(img: np.ndarray, kps: list[Keypoint], corners: np.ndarray | None = None) -> np.ndarray:
    out = img.copy()
    if corners is not None:
        for x, y in corners:
            cv2.drawMarker(out, (int(round(x)), int(round(y))), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 6, 1)
    for kp in kps:
        col = (0, 255, 0) if kp.refined else (0, 200, 255)
        c = tuple(np.round(kp.uv * 16).astype(int))
        cv2.circle(out, c, 6 * 16, col, 1, cv2.LINE_AA, 4)
        cv2.putText(out, f"{kp.base_idx} {kp.side_idx}", (int(kp.uv[0]) + 7, int(kp.uv[1]) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return out
