from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

import cv2
import numpy as np

from level1.background import median_background, sample_evenly

from .config import get
from .court_prior import CourtPrior

# Returns a fresh iterator of BGR frames so the clip can be read more than once
FrameSource = Callable[[], Iterator[np.ndarray]]


# One ball candidate blob with a ball likeness score between 0 and 1
@dataclass
class Candidate:
    x: float
    y: float
    area: float
    aspect: float
    score: float


# Returns an odd kernel size of at least 1
def _odd(k: int) -> int:
    return max(1, int(k) | 1)


# Elliptical structuring element of size k
def _kernel(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(k)), max(1, int(k))))


# Wraps a list of frames as a re-iterable frame source
def frames_from_list(frames: Iterable[np.ndarray]) -> FrameSource:
    lst = list(frames)
    return lambda: iter(lst)


# Finds small moving blobs that could be the ball with background subtraction and blob filtering
class BallDetector:
    # Stores the detector config and the optional Level 1 court prior
    def __init__(self, cfg: dict[str, Any], prior: CourtPrior | None = None):
        self.d = get(cfg, "detector")
        self.size_prior = prior is not None and bool(get(cfg, "court_prior.size_prior", False))
        self.prior = prior

    # Gray and lightly blurred version of a frame
    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        k = _odd(self.d["blur_ksize"])
        return cv2.GaussianBlur(g, (k, k), 0) if k > 1 else g

    # Median background from evenly sampled frames using the Level 1 implementation
    def background(self, frames: FrameSource) -> np.ndarray:
        imgs = sample_evenly(list(frames()), int(self.d["bg_num_frames"]))
        bg, _, _ = median_background(imgs, float("inf"))
        return bg

    # Yields each frame with its foreground mask for the configured method
    def foreground_masks(self, frames: FrameSource, bg: np.ndarray | None = None
                         ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        thr, method = self.d["diff_threshold"], self.d["method"]
        if method == "median":
            g_bg = self._prep(bg if bg is not None else self.background(frames))
            for f in frames():
                yield f, (cv2.absdiff(self._prep(f), g_bg) > thr).astype(np.uint8) * 255
        elif method == "diff3":
            it = frames()
            cur = next(it, None)
            if cur is None:
                return
            prev, g_cur = None, self._prep(cur)
            for nxt in it:
                g_nxt = self._prep(nxt)
                d_back = cv2.absdiff(g_cur, prev) if prev is not None else cv2.absdiff(g_nxt, g_cur)
                d_fwd = cv2.absdiff(g_nxt, g_cur)
                yield cur, (cv2.min(d_back, d_fwd) > thr).astype(np.uint8) * 255
                prev, cur, g_cur = g_cur, nxt, g_nxt
            d_back = cv2.absdiff(g_cur, prev) if prev is not None else np.zeros_like(g_cur)
            yield cur, (d_back > thr).astype(np.uint8) * 255
        elif method == "mog2":
            sub = cv2.createBackgroundSubtractorMOG2(history=int(self.d["mog2_history"]),
                                                     varThreshold=self.d["mog2_var_threshold"], detectShadows=True)
            for f in frames():
                yield f, (sub.apply(f) > 200).astype(np.uint8) * 255
        else:
            raise ValueError(f"unknown detector method {method}")

    # Cleans a foreground mask and returns the ball candidates in it best first
    def candidates(self, bgr: np.ndarray, mask: np.ndarray) -> list[Candidate]:
        d = self.d
        if self.prior is not None:
            mask = cv2.bitwise_and(mask, self.prior.roi_mask)
        if d["open_ksize"] > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(d["open_ksize"]))
        if d["dilate_ksize"] > 1:
            mask = cv2.dilate(mask, _kernel(d["dilate_ksize"]))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        people = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= d["player_area"]]
        m = d["player_margin"]
        keep = []
        for i in range(1, n):
            x0, y0, w, h, area = stats[i]
            if not d["min_area"] <= area <= d["max_area"]:
                continue
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > d["max_aspect"]:
                continue
            cx, cy = cents[i]
            if any(px - m <= cx <= px + pw + m and py - m <= cy <= py + ph + m for px, py, pw, ph, _ in people):
                continue
            keep.append((i, float(cx), float(cy), float(area), float(aspect)))
        if not keep:
            return []
        exp_d = (self.prior.expected_diameter_px(np.array([[k[1], k[2]] for k in keep]))
                 if self.size_prior else np.full(len(keep), np.nan))
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        out = [Candidate(cx, cy, area, aspect, self._score(hsv, labels == i, area, aspect, e))
               for (i, cx, cy, area, aspect), e in zip(keep, exp_d)]
        out.sort(key=lambda c: c.score, reverse=True)
        return out[: int(d["max_candidates"])]

    # Soft score from color and brightness and size and shape where color is only a hint since blur washes it out
    @staticmethod
    def _score(hsv: np.ndarray, blob: np.ndarray, area: float, aspect: float, exp_diam: float) -> float:
        h, s, v = (float(hsv[..., k][blob].mean()) for k in range(3))
        hue = np.exp(-((h - 35.0) / 15.0) ** 2) * min(1.0, s / 80.0)
        bright = min(1.0, v / 180.0)
        # expected blob area is the ball disk stretched by blur and grown by the dilation
        target = 20.0 if np.isnan(exp_diam) else max(4.0, 2.5 * np.pi / 4 * (exp_diam + 2) ** 2)
        size = float(np.exp(-((np.log(max(area, 1.0)) - np.log(target)) / 1.2) ** 2))
        shape = 1.0 / np.sqrt(aspect)
        return 0.35 * hue + 0.25 * bright + 0.25 * size + 0.15 * shape

    # Returns the candidate list for every frame of a clip
    def detect_clip(self, frames: FrameSource, bg: np.ndarray | None = None) -> list[list[Candidate]]:
        return [self.candidates(f, m) for f, m in self.foreground_masks(frames, bg)]
