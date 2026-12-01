from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import cv2
import numpy as np

from .config import get
from .court_model import COURT_LENGTH, DOUBLES_WIDTH, MATCH_BASELINE_FAMILY, MATCH_SIDELINE_FAMILY, CourtModel
from .homography import (DegenerateConfigurationError, apply_homography, dlt_homography, dlt_homography_batch,
                         invert_homography)
from .keypoints import Keypoint
from .line_detect import Line


# Result of matching the court model to the image with the chosen homography and its support
@dataclass
class FitResult:
    status: str
    H_court2img: np.ndarray | None
    H_img2court: np.ndarray | None
    keypoints_px: dict[int, tuple[float, float]]
    inlier_ids: list[int]
    score: float
    n_hypotheses: int
    n_scored: int
    reproj_rms_px: float | None
    line_score: float = float("-inf")
    timings: dict[str, float] = field(default_factory=dict)


# Model line centerline positions with Y for the baseline family and X for the sideline family in matching order
def model_line_positions(model: CourtModel) -> tuple[np.ndarray, np.ndarray]:
    ys = np.array([model.centerline(n)[0, 1] for n in MATCH_BASELINE_FAMILY])
    xs = np.array([model.centerline(n)[0, 0] for n in MATCH_SIDELINE_FAMILY])
    return ys, xs


# Sorts baseline family lines far to near and sidelines left to right keeping only sidelines through the vanishing point when possible
def ordered_lines(lines: list[Line], W: int, H: int) -> tuple[list[Line], list[Line]]:
    base = [l for l in lines if l.family == "baseline" and abs(l.b) > 1e-9]
    side = [l for l in lines if l.family == "sideline" and abs(l.a) > 1e-9]
    if sum(l.confident for l in side) >= 2:
        side = [l for l in side if l.confident]
    base.sort(key=lambda l: -(l.a * W / 2 + l.c) / l.b)
    side.sort(key=lambda l: -(l.b * H + l.c) / l.a)
    return base, side


# Points spaced along every on plane model centerline used for the quick score
def court_sample_points(model: CourtModel, spacing: float) -> np.ndarray:
    pts = []
    for l in model.lines(on_plane_only=True):
        p = model.centerline(l.name)
        n = max(2, int(np.linalg.norm(p[1] - p[0]) / spacing) + 1)
        pts.append(p[0] + (p[1] - p[0]) * np.linspace(0.0, 1.0, n)[:, None])
    return np.vstack(pts)


# Signed area of quadrilaterals given as N by 4 by 2 corner arrays
def quad_signed_area(q: np.ndarray) -> np.ndarray:
    x, y = q[..., 0], q[..., 1]
    return 0.5 * (x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y).sum(axis=-1)


# True for quadrilaterals whose corners turn the same way at every vertex
def quad_convex(q: np.ndarray) -> np.ndarray:
    a = np.roll(q, -1, axis=-2) - q
    b = np.roll(q, -2, axis=-2) - np.roll(q, -1, axis=-2)
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return np.all(cross > 0, axis=-1) | np.all(cross < 0, axis=-1)


# Builds every ordered pairing of two image lines per family with two model lines per family and returns image and model corner sets
def build_hypotheses(base: list[Line], side: list[Line], model: CourtModel, W: int, H: int,
                     max_extent: float) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = model_line_positions(model)
    P = np.full((len(base), len(side), 2), np.nan)
    for i, lb in enumerate(base):
        for j, ls in enumerate(side):
            p = np.cross(lb.abc, ls.abc)
            if abs(p[2]) > 1e-12:
                P[i, j] = p[:2] / p[2]
    img_quads, img_idx = [], []
    lo, hi = np.array([-max_extent * W, -max_extent * H]), np.array([(1 + max_extent) * W, (1 + max_extent) * H])
    for b1, b2 in combinations(range(len(base)), 2):
        for s1, s2 in combinations(range(len(side)), 2):
            q = np.array([P[b1, s1], P[b1, s2], P[b2, s2], P[b2, s1]])
            if np.isfinite(q).all() and np.all((q >= lo) & (q <= hi)):
                img_quads.append(q)
                img_idx.append((b1, b2, s1, s2))
    if not img_quads:
        return np.zeros((0, 4, 2)), np.zeros((0, 4, 2))
    img_quads = np.array(img_quads)
    img_quads = img_quads[quad_convex(img_quads) & (quad_signed_area(img_quads) > 0)]
    mod_quads = []
    for m1, m2 in combinations(range(len(ys)), 2):
        for n1, n2 in combinations(range(len(xs)), 2):
            mod_quads.append([[xs[n1], ys[m1]], [xs[n2], ys[m1]], [xs[n2], ys[m2]], [xs[n1], ys[m2]]])
    return img_quads, np.array(mod_quads, float)


# Homographies for every image quad and model quad pair by composing normalized DLT maps through the unit square
def pair_homographies(img_quads: np.ndarray, mod_quads: np.ndarray) -> np.ndarray:
    unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    A_img = dlt_homography_batch(np.repeat(unit[None], len(img_quads), axis=0), img_quads)
    A_mod = dlt_homography_batch(np.repeat(unit[None], len(mod_quads), axis=0), mod_quads)
    H = np.einsum("aij,bjk->abik", A_img, np.linalg.inv(A_mod)).reshape(-1, 3, 3)
    return H / H[:, 2:3, 2:3]


# Vectorized plausibility gates for court to image homographies returning a keep mask
def plausible(Hc: np.ndarray, W: int, H: int, cfg: dict[str, Any]) -> np.ndarray:
    f = get(cfg, "fit")
    keep = np.isfinite(Hc).all(axis=(1, 2))
    Hs = np.where(keep[:, None, None], Hc, np.eye(3))
    S_img = np.diag([1.0 / W, 1.0 / W, 1.0])
    S_court = np.diag([COURT_LENGTH, COURT_LENGTH, 1.0])
    keep &= np.linalg.cond(S_img @ Hs @ S_court) <= float(f["max_cond"])
    corners = np.array([[0, 0, 1], [DOUBLES_WIDTH, 0, 1], [DOUBLES_WIDTH, COURT_LENGTH, 1], [0, COURT_LENGTH, 1]], float)
    uvw = np.einsum("nij,mj->nmi", Hs, corners)
    w = uvw[..., 2]
    keep &= np.all(w > 0, axis=1) | np.all(w < 0, axis=1)
    uv = uvw[..., :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)[..., None]
    keep &= quad_convex(uv)
    far_y = 0.5 * (uv[:, 0, 1] + uv[:, 1, 1])
    near_y = 0.5 * (uv[:, 2, 1] + uv[:, 3, 1])
    keep &= far_y < near_y
    keep &= np.abs(quad_signed_area(uv)) >= f["min_area_frac"] * W * H
    return keep


# Quick score of many hypotheses as hits minus penalty times misses at sampled model points inside the image
def coarse_scores(Hc: np.ndarray, samples: np.ndarray, hit_mask: np.ndarray, penalty: float) -> np.ndarray:
    h, w = hit_mask.shape
    S = np.c_[samples, np.ones(len(samples))].astype(np.float32)
    uvw = np.einsum("nij,mj->nmi", Hc.astype(np.float32), S)
    z = uvw[..., 2]
    u = np.rint(uvw[..., 0] / z).astype(np.int64)
    v = np.rint(uvw[..., 1] / z).astype(np.int64)
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    flat = np.where(inside, v * w + u, 0)
    hit = hit_mask.ravel()[flat] & inside
    return hit.sum(axis=1) - penalty * (inside & ~hit).sum(axis=1)


# Draws the projected painted bands of all on plane model lines into a uint8 canvas
def render_model(H_c2i: np.ndarray, model: CourtModel, shape: tuple[int, int]) -> np.ndarray:
    canvas = np.zeros(shape, np.uint8)
    for l in model.lines(on_plane_only=True):
        poly = np.c_[model.band_polygon(l.name), np.ones(4)] @ H_c2i.T
        cl = np.c_[model.centerline(l.name), np.ones(2)] @ H_c2i.T
        if np.any(poly[:, 2] <= 0) or np.any(cl[:, 2] <= 0):
            continue
        pix = poly[:, :2] / poly[:, 2:3]
        if np.abs(pix).max() > 1e5:
            continue
        cv2.fillConvexPoly(canvas, np.round(pix * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        c = np.round(cl[:, :2] / cl[:, 2:3] * 16).astype(np.int32)
        cv2.line(canvas, tuple(c[0]), tuple(c[1]), 1, 1, cv2.LINE_8, 4)
    return canvas


# Counts projected model pixels that land on and off the line mask inside the image
def raster_counts(H_c2i: np.ndarray, mask: np.ndarray, model: CourtModel) -> tuple[int, int]:
    canvas = render_model(H_c2i, model, mask.shape)
    on = mask > 0
    return int(np.count_nonzero(canvas & on)), int(np.count_nonzero(canvas & ~on))


# Score with the model rasterized at the true line width as hits minus penalty times misses inside the image
def raster_score(H_c2i: np.ndarray, mask: np.ndarray, model: CourtModel, penalty: float) -> float:
    hits, misses = raster_counts(H_c2i, mask, model)
    return hits - penalty * misses


# Pairs each projected model keypoint with the nearest unused candidate keypoint within a distance
def associate(H_c2i: np.ndarray, model_kps: np.ndarray, cands: list[Keypoint], max_px: float) -> dict[int, np.ndarray]:
    if not cands:
        return {}
    proj = apply_homography(H_c2i, model_kps)
    C = np.array([k.uv for k in cands])
    D = np.linalg.norm(proj[:, None, :] - C[None, :, :], axis=2)
    pairs = sorted((D[i, j], i, j) for i in range(len(proj)) for j in range(len(C)) if D[i, j] <= max_px)
    used_m, used_c, out = set(), set(), {}
    for _, i, j in pairs:
        if i in used_m or j in used_c:
            continue
        used_m.add(i)
        used_c.add(j)
        out[i + 1] = C[j]
    return out


# RANSAC over 4 point samples with normalized DLT then a refit on all inliers returning H and inlier IDs
def ransac_homography(xy: np.ndarray, uv: np.ndarray, ids: list[int], thresh: float, iters: int,
                      rng: np.random.Generator) -> tuple[np.ndarray | None, list[int]]:
    n = len(ids)
    if n < 4:
        return None, []
    best, best_key = None, None
    needed, it = iters, 0
    while it < min(iters, needed):
        s = np.arange(4) if n == 4 else rng.choice(n, 4, replace=False)
        it += 1
        try:
            Hs = dlt_homography(xy[s], uv[s])
        except DegenerateConfigurationError:
            continue
        err = np.linalg.norm(apply_homography(Hs, xy) - uv, axis=1)
        inl = err <= thresh
        key = (int(inl.sum()), -float(err[inl].sum()))
        if best_key is None or key > best_key:
            best, best_key = inl, key
            w4 = (inl.sum() / n) ** 4
            needed = 1 if w4 >= 1.0 else int(np.ceil(np.log(1 - 0.999) / np.log(1 - w4))) if w4 > 0 else iters
        if n == 4:
            break
    if best is None or best.sum() < 4:
        return None, []
    try:
        H = dlt_homography(xy[best], uv[best])
    except DegenerateConfigurationError:
        return None, []
    return H, [ids[i] for i in np.nonzero(best)[0]]


# Refines a hypothesis with candidate keypoints over a few rounds of association and RANSAC
def refine(H_c2i: np.ndarray, cands: list[Keypoint], model_kps: np.ndarray, cfg: dict[str, Any],
           rng: np.random.Generator) -> tuple[np.ndarray | None, list[int], dict[int, np.ndarray]]:
    f = get(cfg, "fit")
    H, inliers, assoc = H_c2i, [], {}
    for _ in range(int(f["refine_rounds"])):
        assoc = associate(H, model_kps, cands, f["assoc_px"])
        ids = sorted(assoc)
        if len(ids) < 4:
            return None, [], assoc
        xy = model_kps[np.array(ids) - 1]
        uv = np.array([assoc[i] for i in ids])
        Hn, inliers = ransac_homography(xy, uv, ids, f["ransac_px"], int(f["ransac_iters"]), rng)
        if Hn is None:
            return None, [], assoc
        H = Hn
    return H, inliers, assoc


# Matches the court model to the detected lines and keypoints and returns the estimated homography
def fit_model(lines: list[Line], cands: list[Keypoint], mask: np.ndarray, cfg: dict[str, Any]) -> FitResult:
    f = get(cfg, "fit")
    h, w = mask.shape
    model = CourtModel.from_config(cfg)
    model_kps = model.centerline_keypoints()
    rng = np.random.default_rng(int(get(cfg, "seeds.ransac")))
    t = {}

    t0 = time.perf_counter()
    base, side = ordered_lines(lines, w, h)
    img_quads, mod_quads = build_hypotheses(base, side, model, w, h, f["max_point_extent"])
    Hall_raw = pair_homographies(img_quads, mod_quads) if len(img_quads) else np.zeros((0, 3, 3))
    n_hyp = len(Hall_raw)
    hit_mask = cv2.dilate(mask, np.ones((2 * int(f["coarse_tolerance_px"]) + 1,) * 2, np.uint8)) > 0
    samples = court_sample_points(model, f["coarse_spacing_m"])
    keep_H, keep_s = [], []
    chunk = int(f["chunk"])
    for s in range(0, n_hyp, chunk):
        Hc = Hall_raw[s:s + chunk]
        ok = plausible(Hc, w, h, cfg)
        Hc = Hc[ok]
        if len(Hc) == 0:
            continue
        sc = np.concatenate([coarse_scores(Hc[i:i + 4000], samples, hit_mask, f["penalty"])
                             for i in range(0, len(Hc), 4000)])
        keep_H.append(Hc)
        keep_s.append(sc)
    t["hypotheses"] = time.perf_counter() - t0
    empty = FitResult("auto_failed", None, None, {}, [], float("-inf"), n_hyp, 0, None, timings=t)
    if not keep_H:
        return empty
    Hall, sall = np.concatenate(keep_H), np.concatenate(keep_s)
    n_scored = len(Hall)

    t0 = time.perf_counter()
    order = np.argsort(-sall)[: int(f["coarse_keep"])]
    fine = sorted(((raster_score(Hall[i], mask, model, f["penalty"]), i) for i in order), reverse=True)
    top = [Hall[i] for _, i in fine[: int(f["top_k"])]]
    t["scoring"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    best = None
    for Hh in top:
        Hr, inl, assoc = refine(Hh, cands, model_kps, cfg, rng)
        if Hr is None:
            continue
        sc = raster_score(Hr, mask, model, f["penalty"])
        if best is None or sc > best[0]:
            best = (sc, Hr, inl, assoc)
    t["refine"] = time.perf_counter() - t0
    line_score = fine[0][0]
    if best is None:
        Hh = top[0]
        return FitResult("auto_failed", Hh, invert_homography(Hh), {}, [], line_score, n_hyp, n_scored, None,
                         line_score, t)
    sc, Hr, inl, assoc = best
    xy = model_kps[np.array(inl) - 1]
    uv = np.array([assoc[i] for i in inl])
    rms = float(np.sqrt(np.mean(np.sum((apply_homography(Hr, xy) - uv) ** 2, axis=1))))
    status = "ok" if len(inl) >= int(f["confident_inliers"]) else "low_confidence"
    if rms > f["max_rms_px"] or sc <= 0 or sc < float(f["min_score_ratio"]) * line_score:
        status = "auto_failed"
    if len(inl) < int(f["confident_inliers"]):
        hits, misses = raster_counts(Hr, mask, model)
        if hits < float(f["min_hit_ratio_few"]) * max(hits + misses, 1):
            status = "auto_failed"
    kps = {i: (float(assoc[i][0]), float(assoc[i][1])) for i in inl}
    return FitResult(status, Hr, invert_homography(Hr), kps, sorted(inl), sc, n_hyp, n_scored, rms, line_score, t)


# Draws the projected model lines and the inlier keypoints on top of an image
def draw_model_overlay(img: np.ndarray, H_c2i: np.ndarray | None, model: CourtModel,
                       keypoints: dict[int, tuple[float, float]] | None = None) -> np.ndarray:
    out = img.copy()
    if H_c2i is None:
        return out
    for l in model.lines(on_plane_only=True):
        c = np.c_[model.centerline(l.name), np.ones(2)] @ H_c2i.T
        if np.any(c[:, 2] <= 0):
            continue
        p = np.round(c[:, :2] / c[:, 2:3] * 16).astype(np.int64)
        if np.abs(p).max() > 2 ** 30:
            continue
        cv2.line(out, tuple(map(int, p[0])), tuple(map(int, p[1])), (0, 255, 255), 1, cv2.LINE_AA, 4)
    for k, (u, v) in (keypoints or {}).items():
        cv2.circle(out, (int(round(u * 16)), int(round(v * 16))), 5 * 16, (0, 0, 255), 1, cv2.LINE_AA, 4)
        cv2.putText(out, str(k), (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return out
