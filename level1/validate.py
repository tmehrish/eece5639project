from __future__ import annotations

from typing import Any

import numpy as np

from .config import get
from .court_model import BOUNDARY_NAMES, COURT_LENGTH, DOUBLES_WIDTH, CourtModel
from .homography import apply_homography

BASELINE_PAIR = ("far_baseline", "near_baseline")
SIDELINE_PAIRS = (("left_doubles", "right_doubles"), ("left_singles", "right_singles"))


# Difference in cm between an estimated and a reference homography sampled along each boundary line
def boundary_error_cm(H_est_img2court: np.ndarray, H_true_court2img: np.ndarray, spacing_m: float = 0.25) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tot_all, perp_all = [], []
    for name, b in CourtModel().boundary_lines().items():
        p0, p1 = b["p0"], b["p1"]
        n = int(np.floor(np.linalg.norm(p1 - p0) / spacing_m)) + 1
        pts = p0 + (p1 - p0) * np.linspace(0.0, 1.0, n)[:, None]
        err = apply_homography(H_est_img2court, apply_homography(H_true_court2img, pts)) - pts
        tot = np.linalg.norm(err, axis=1) * 100.0
        perp = np.abs(err @ b["inside_normal"]) * 100.0
        out[name] = {"mean": float(tot.mean()), "max": float(tot.max()), "perp_mean": float(perp.mean())}
        tot_all.append(tot)
        perp_all.append(perp)
    tot_all, perp_all = np.concatenate(tot_all), np.concatenate(perp_all)
    out["mean"], out["max"], out["perp_mean"] = float(tot_all.mean()), float(tot_all.max()), float(perp_all.mean())
    return out


# Regular grid of court points over the doubles court with an optional margin
def court_grid(step_m: float, margin_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(-margin_m, DOUBLES_WIDTH + margin_m + 1e-9, step_m)
    ys = np.arange(-margin_m, COURT_LENGTH + margin_m + 1e-9, step_m)
    return xs, ys


# Agreement in cm between the automatic and manual homography over a court grid and along each boundary line
def vs_manual_cm(H_auto_img2court: np.ndarray, H_manual_court2img: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    v = get(cfg, "validate")
    b = boundary_error_cm(H_auto_img2court, H_manual_court2img, float(v["boundary_spacing_m"]))
    xs, ys = court_grid(float(v["grid_m"]))
    g = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    d = np.linalg.norm(apply_homography(H_auto_img2court, apply_homography(H_manual_court2img, g)) - g, axis=1) * 100.0
    return {"mean": float(d.mean()), "max": float(d.max()), "per_line": {n: b[n]["mean"] for n in BOUNDARY_NAMES}}


# Angle in degrees between two direction vectors ignoring their sign
def angle_between_deg(d1: np.ndarray, d2: np.ndarray) -> float:
    c = abs(float(d1 @ d2)) / (np.linalg.norm(d1) * np.linalg.norm(d2))
    return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))))


# Maps detected image lines through H and returns the best supported detected line for each model line in court meters
def match_lines_to_model(lines: list, H_img2court: np.ndarray, model: CourtModel, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    v = get(cfg, "validate")
    names = BASELINE_PAIR + tuple(n for p in SIDELINE_PAIRS for n in p)
    best: dict[str, tuple[float, np.ndarray]] = {}
    for l in lines:
        seg = apply_homography(H_img2court, np.asarray(l.endpoints, dtype=np.float64))
        if not np.all(np.isfinite(seg)):
            continue
        d = seg[1] - seg[0]
        if np.linalg.norm(d) < 1e-6:
            continue
        mid = seg.mean(axis=0)
        for name in names:
            c = model.centerline(name)
            md = c[1] - c[0]
            if angle_between_deg(d, md) > float(v["match_angle_deg"]):
                continue
            n = np.array([-md[1], md[0]]) / np.linalg.norm(md)
            if abs((mid - c[0]) @ n) > float(v["match_dist_m"]):
                continue
            if name not in best or l.support > best[name][0]:
                best[name] = (float(l.support), seg)
    return {k: s for k, (_, s) in best.items()}


# Angle between the two baselines and between the outermost pair of opposite sidelines after mapping detected lines through H
def parallelism_deg(lines: list, H_img2court: np.ndarray, model: CourtModel, cfg: dict[str, Any]) -> dict[str, float | None]:
    m = match_lines_to_model(lines, H_img2court, model, cfg)
    out: dict[str, float | None] = {"baselines": None, "sidelines": None}
    if all(n in m for n in BASELINE_PAIR):
        a, b = (m[n][1] - m[n][0] for n in BASELINE_PAIR)
        out["baselines"] = angle_between_deg(a, b)
    for pair in SIDELINE_PAIRS:
        if all(n in m for n in pair):
            a, b = (m[n][1] - m[n][0] for n in pair)
            out["sidelines"] = angle_between_deg(a, b)
            break
    return out


# Percent error of the court length to width ratio measured from the widest rectangle of detected keypoints mapped through H
def aspect_error_pct(kps: dict[int, tuple[float, float]], H_img2court: np.ndarray, model_xy: np.ndarray) -> float | None:
    at = {(round(float(model_xy[k - 1, 0]), 4), round(float(model_xy[k - 1, 1]), 4)): k for k in kps}
    xs = sorted({x for x, _ in at})
    ys = sorted({y for _, y in at})
    best, best_area = None, 0.0
    for i, x1 in enumerate(xs):
        for x2 in xs[i + 1:]:
            for j, y1 in enumerate(ys):
                for y2 in ys[j + 1:]:
                    ids = [at.get(c) for c in ((x1, y1), (x2, y1), (x1, y2), (x2, y2))]
                    area = (x2 - x1) * (y2 - y1)
                    if None not in ids and area > best_area:
                        best, best_area = (ids, x2 - x1, y2 - y1), area
    if best is None:
        return None
    ids, w_nom, l_nom = best
    c = apply_homography(H_img2court, np.array([kps[k] for k in ids], dtype=np.float64))
    if not np.all(np.isfinite(c)):
        return None
    w = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[3] - c[2]))
    l = 0.5 * (np.linalg.norm(c[2] - c[0]) + np.linalg.norm(c[3] - c[1]))
    return float(abs((l / w) / (l_nom / w_nom) - 1.0) * 100.0)


# Pixel distance from each model keypoint projected through H to its label with NaN where the label is outside the image
def keypoint_errors(H_court2img: np.ndarray, labels: np.ndarray, model_xy: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    W, H = size
    lab = np.asarray(labels, dtype=np.float64)
    inside = (lab[:, 0] >= 0) & (lab[:, 0] < W) & (lab[:, 1] >= 0) & (lab[:, 1] < H)
    err = np.linalg.norm(apply_homography(H_court2img, model_xy) - lab, axis=1)
    err[~inside] = np.nan
    return err


# Checks the success gates on reprojection RMS and parallelism and aspect where a metric that could not be measured is skipped
def passes_gates(validation: dict[str, Any], cfg: dict[str, Any]) -> bool:
    v = get(cfg, "validate")
    rms = validation.get("reproj_rms_px")
    if rms is not None and rms > float(v["max_rms_px"]):
        return False
    par = validation.get("parallelism_deg") or {}
    if any(a is not None and a > float(v["max_parallel_deg"]) for a in par.values()):
        return False
    asp = validation.get("aspect_error_pct")
    return asp is None or asp <= float(v["max_aspect_pct"])


# A result counts as a success when the automatic fit was accepted with full confidence and it passes all gates
def is_success(result: Any, cfg: dict[str, Any]) -> bool:
    return result.source == "auto" and result.status == "ok" and passes_gates(result.validation or {}, cfg)
