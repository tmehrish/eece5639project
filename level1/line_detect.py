from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import get


# Image line a x + b y + c = 0 with a^2 + b^2 = 1 plus its family and support and visible extent
@dataclass
class Line:
    a: float
    b: float
    c: float
    family: str
    support: int
    endpoints: np.ndarray
    confident: bool = True

    # Line coefficients as an array
    @property
    def abc(self) -> np.ndarray:
        return np.array([self.a, self.b, self.c])

    # Unit direction vector along the line
    @property
    def direction(self) -> np.ndarray:
        return np.array([-self.b, self.a])

    # Angle of the line from horizontal in degrees between minus 90 and 90
    @property
    def angle_deg(self) -> float:
        return line_angle_deg(self.a, self.b)

    # Signed distances in pixels from points to the line
    def distance(self, pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(pts)
        return p[:, 0] * self.a + p[:, 1] * self.b + self.c


# Angle from horizontal in degrees between minus 90 and 90 of the line with normal a b
def line_angle_deg(a: float, b: float) -> float:
    ang = np.degrees(np.arctan2(a, -b))
    return float((ang + 90.0) % 180.0 - 90.0)


# Converts segments x1 y1 x2 y2 to normal form theta in 0 to pi and rho
def segments_to_theta_rho(segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = segs[:, 2:4] - segs[:, 0:2]
    theta = (np.arctan2(d[:, 1], d[:, 0]) + np.pi / 2) % np.pi
    rho = segs[:, 0] * np.cos(theta) + segs[:, 1] * np.sin(theta)
    return theta, rho


# Runs Canny on the mask and probabilistic Hough and returns segments as an N by 4 array
def detect_segments(mask: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    L = get(cfg, "lines")
    edges = cv2.Canny(mask, L["canny_low"], L["canny_high"])
    segs = cv2.HoughLinesP(edges, L["hough_rho"], np.radians(L["hough_theta_deg"]), int(L["hough_threshold"]),
                           minLineLength=L["min_line_length"], maxLineGap=L["max_line_gap"])
    return np.zeros((0, 4)) if segs is None else np.asarray(segs).reshape(-1, 4).astype(np.float64)


# Groups segments whose theta and rho are close into clusters and returns lists of segment indices
def merge_segments(segs: np.ndarray, dtheta_deg: float, drho_px: float) -> list[list[int]]:
    if len(segs) == 0:
        return []
    theta, rho = segments_to_theta_rho(segs)
    length = np.linalg.norm(segs[:, 2:4] - segs[:, 0:2], axis=1)
    dth = np.radians(dtheta_deg)
    clusters: list[list[int]] = []
    reps: list[tuple[float, float]] = []
    for i in np.argsort(-length):
        placed = False
        for k, (t0, r0) in enumerate(reps):
            dt = abs(theta[i] - t0)
            same = dt < dth and abs(rho[i] - r0) < drho_px
            wrapped = np.pi - dt < dth and abs(rho[i] + r0) < drho_px
            if same or wrapped:
                clusters[k].append(int(i))
                placed = True
                break
        if not placed:
            clusters.append([int(i)])
            reps.append((theta[i], rho[i]))
    return clusters


# Robust total least squares fit with cv2 fitLine and Huber loss returning a b c with a^2 + b^2 = 1
def fit_line_tls(pts: np.ndarray) -> np.ndarray:
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    a, b = float(vy), float(-vx)
    n = np.hypot(a, b)
    a, b = a / n, b / n
    return np.array([a, b, -(a * x0 + b * y0)])


# Samples points along segments so longer segments carry more weight in a fit
def points_along_segments(segs: np.ndarray, step: float = 2.0) -> np.ndarray:
    pts = []
    for x1, y1, x2, y2 in segs:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(np.array([x1, y1]) * (1 - t) + np.array([x2, y2]) * t)
    return np.vstack(pts)


# Refits a line to mask pixels within the band and the visible extent until it stops moving
def refine_line(abc: np.ndarray, mask_pts: np.ndarray, extent: tuple[float, float], band: float,
                margin: float, iters: int) -> tuple[np.ndarray, np.ndarray]:
    sel = np.zeros(0, int)
    for _ in range(iters):
        a, b, c = abc
        d = mask_pts @ np.array([a, b]) + c
        t = mask_pts @ np.array([-b, a])
        sel = np.nonzero((np.abs(d) <= band) & (t >= extent[0] - margin) & (t <= extent[1] + margin))[0]
        if len(sel) < 2:
            return abc, sel
        new = fit_line_tls(mask_pts[sel])
        if new[:2] @ abc[:2] < 0:
            new = -new
        moved = abs(new[2] - abc[2]) + np.abs(new[:2] - abc[:2]).sum() * 1000.0
        abc = new
        if moved < 1e-3:
            break
    a, b, c = abc
    d = mask_pts @ np.array([a, b]) + c
    t = mask_pts @ np.array([-b, a])
    sel = np.nonzero((np.abs(d) <= band) & (t >= extent[0] - margin) & (t <= extent[1] + margin))[0]
    return abc, sel


# Least squares vanishing point of lines weighted by support or None when it is ill conditioned
def vanishing_point(lines: list[Line]) -> np.ndarray | None:
    if len(lines) < 2:
        return None
    A = np.array([[l.a, l.b] for l in lines])
    rhs = -np.array([l.c for l in lines])
    w = np.sqrt(np.array([l.support for l in lines], float))
    M = A * w[:, None]
    if np.linalg.cond(M) > 1e8:
        return None
    vp, *_ = np.linalg.lstsq(M, rhs * w, rcond=None)
    return vp


# Angle in degrees between a line and the direction from its midpoint to a point
def angle_to_point_deg(line: Line, p: np.ndarray) -> float:
    mid = line.endpoints.mean(axis=0)
    v = p - mid
    n = np.linalg.norm(v)
    if n < 1e-9:
        return 0.0
    cosang = abs(v @ line.direction) / n
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


# Finds the vanishing point above the sidelines by consensus over pairwise intersections and marks sidelines far from it as low confidence
def check_vanishing_point(lines: list[Line], max_angle_deg: float) -> np.ndarray | None:
    side = [l for l in lines if l.family == "sideline"]
    if len(side) < 2:
        return None
    best, best_score = None, -1.0
    for i in range(len(side)):
        for j in range(i + 1, len(side)):
            p = np.cross(side[i].abc, side[j].abc)
            if abs(p[2]) < 1e-12:
                continue
            p = p[:2] / p[2]
            if p[1] >= min(side[i].endpoints[:, 1].min(), side[j].endpoints[:, 1].min()):
                continue
            score = sum(l.support for l in side if angle_to_point_deg(l, p) <= max_angle_deg)
            if score > best_score:
                best, best_score = p, score
    if best is None:
        return None
    inliers = [l for l in side if angle_to_point_deg(l, best) <= max_angle_deg]
    vp = vanishing_point(inliers) if len(inliers) >= 2 else best
    if vp is None:
        vp = best
    for l in side:
        l.confident = angle_to_point_deg(l, vp) <= max_angle_deg
    return vp


# Detects court line candidates from the mask with Hough then refines and classifies and ranks them
def detect_lines(mask: np.ndarray, cfg: dict[str, Any]) -> tuple[list[Line], np.ndarray]:
    L = get(cfg, "lines")
    segs = detect_segments(mask, cfg)
    ys, xs = np.nonzero(mask)
    mask_pts = np.c_[xs, ys].astype(np.float64)
    lines: list[Line] = []
    for cl in merge_segments(segs, L["merge_dtheta_deg"], L["merge_drho_px"]):
        seed_pts = points_along_segments(segs[cl])
        abc = fit_line_tls(seed_pts)
        t_seed = seed_pts @ np.array([-abc[1], abc[0]])
        abc, sel = refine_line(abc, mask_pts, (t_seed.min(), t_seed.max()), L["refine_band_px"],
                               L["extent_margin_px"], int(L["refine_iters"]))
        if len(sel) < L["min_support"]:
            continue
        a, b, c = abc
        t = mask_pts[sel] @ np.array([-b, a])
        t0, t1 = np.percentile(t, [1, 99])
        foot = -c * np.array([a, b])
        ends = np.array([foot + t0 * np.array([-b, a]), foot + t1 * np.array([-b, a])])
        fam = "baseline" if abs(line_angle_deg(a, b)) < L["horiz_max_deg"] else "sideline"
        lines.append(Line(float(a), float(b), float(c), fam, int(len(sel)), ends))
    lines = dedupe_lines(lines, L["merge_dtheta_deg"], L["merge_drho_px"])
    check_vanishing_point(lines, L["vp_max_angle_deg"])
    out = []
    for fam in ("baseline", "sideline"):
        fl = sorted((l for l in lines if l.family == fam), key=lambda l: (not l.confident, -l.support))
        out += fl[: int(L["max_per_family"])]
    return out, segs


# Drops refined lines that converged onto the same image line keeping the one with more support
def dedupe_lines(lines: list[Line], dtheta_deg: float, drho_px: float) -> list[Line]:
    kept: list[Line] = []
    for l in sorted(lines, key=lambda l: -l.support):
        dup = False
        for k in kept:
            cosang = abs(l.a * k.a + l.b * k.b)
            if np.degrees(np.arccos(min(1.0, cosang))) < dtheta_deg:
                mid = l.endpoints.mean(axis=0)
                if abs(k.distance(mid)[0]) < drho_px:
                    dup = True
                    break
        if not dup:
            kept.append(l)
    return kept


# Draws Hough segments thin and refined lines colored by family on top of an image
def draw_lines(img: np.ndarray, lines: list[Line], segs: np.ndarray | None = None) -> np.ndarray:
    out = img.copy()
    if segs is not None:
        for x1, y1, x2, y2 in segs:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (128, 128, 128), 1, cv2.LINE_AA)
    colors = {"baseline": (0, 0, 255), "sideline": (255, 128, 0)}
    for i, l in enumerate(lines):
        col = colors[l.family] if l.confident else (0, 255, 255)
        p0, p1 = np.round(l.endpoints * 16).astype(int)
        cv2.line(out, tuple(p0), tuple(p1), col, 2, cv2.LINE_AA, 4)
        mid = l.endpoints.mean(axis=0).astype(int)
        cv2.putText(out, str(i), (int(mid[0]) + 4, int(mid[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out
