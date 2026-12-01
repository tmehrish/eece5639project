from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import get


# Final line mask with each sub mask and the top hat response kept for debugging and refinement
@dataclass
class LineMask:
    mask: np.ndarray
    hsv: np.ndarray
    tophat: np.ndarray
    tophat_response: np.ndarray
    farin: np.ndarray | None


# Keeps pixels with low saturation and high value
def hsv_mask(img: np.ndarray, s_max: float, v_min: float) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    keep = (hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)
    return keep.astype(np.uint8) * 255


# White top hat of the gray image which keeps bright structures thinner than the kernel
def tophat_response(gray: np.ndarray, ksize: int, shape: str) -> np.ndarray:
    kshape = cv2.MORPH_ELLIPSE if shape == "ellipse" else cv2.MORPH_RECT
    kernel = cv2.getStructuringElement(kshape, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)


# Thresholds the top hat response at a fixed level or with Otsu
def tophat_mask(response: np.ndarray, thresh: float, use_otsu: bool) -> np.ndarray:
    if use_otsu:
        _, m = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return m
    return (response >= thresh).astype(np.uint8) * 255


# Farin test keeping pixels brighter by delta than both neighbors at distance tau horizontally or vertically
def farin_mask(gray: np.ndarray, tau: int, delta: float) -> np.ndarray:
    g = gray.astype(np.int16)
    p = np.pad(g, tau, mode="edge")
    h, w = g.shape
    left, right = p[tau:tau + h, 0:w], p[tau:tau + h, 2 * tau:2 * tau + w]
    up, down = p[0:h, tau:tau + w], p[2 * tau:2 * tau + h, tau:tau + w]
    horiz = (g - left >= delta) & (g - right >= delta)
    vert = (g - up >= delta) & (g - down >= delta)
    return (horiz | vert).astype(np.uint8) * 255


# Removes connected components smaller than min_px pixels
def remove_small_components(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return np.where(keep[labels], 255, 0).astype(np.uint8)


# Builds the line pixel mask from the HSV and top hat tests with optional Farin test and region limit
def compute_line_mask(img: np.ndarray, cfg: dict[str, Any]) -> LineMask:
    m = get(cfg, "mask")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = hsv_mask(img, m["s_max"], m["v_min"])
    resp = tophat_response(gray, int(m["tophat_kernel"]), m["tophat_shape"])
    top = tophat_mask(resp, m["tophat_thresh"], bool(m["tophat_otsu"]))
    mask = cv2.bitwise_and(hsv, top)
    farin = None
    if m["use_farin_test"]:
        farin = farin_mask(gray, int(m["farin_tau"]), float(m["farin_delta"]))
        mask = cv2.bitwise_and(mask, farin)
    if m["roi_top_frac"]:
        mask[: int(round(mask.shape[0] * (1.0 - float(m["roi_top_frac"]))))] = 0
    k = int(m["open_kernel"])
    if k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    mask = remove_small_components(mask, int(m["min_component_px"]))
    return LineMask(mask, hsv, top, resp, farin)


# Puts the final mask and each sub mask side by side for the debug image
def mask_debug_image(lm: LineMask) -> np.ndarray:
    tiles = [lm.hsv, lm.tophat] + ([lm.farin] if lm.farin is not None else []) + [lm.mask]
    names = ["hsv", "tophat"] + (["farin"] if lm.farin is not None else []) + ["final"]
    out = []
    for t, n in zip(tiles, names):
        c = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.putText(c, n, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)
        out.append(cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA))
    while len(out) % 2:
        out.append(np.zeros_like(out[0]))
    return np.vstack([np.hstack(out[i:i + 2]) for i in range(0, len(out), 2)])
