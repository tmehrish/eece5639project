from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from level1.api import court_to_image, image_to_court, load_level1
from level1.court_model import CENTER_X, COURT_LENGTH, DOUBLES_WIDTH, NET_Y
from level1.io_schema import Level1Result

from .config import get, resolve_path

log = logging.getLogger(__name__)

# Level 1 maps only the court plane so a ball in the air does not map to its true court position.
# This module therefore uses H only to limit where to search and how big the ball should look.
# Mapping the bounce to the court and the in or out call stay in Level 3.


# Search region and expected ball size derived from one Level 1 result
@dataclass
class CourtPrior:
    result: Level1Result
    roi_mask: np.ndarray
    ball_diameter_m: float

    # Image positions with a ground point in front of the camera according to the sign of the homogeneous scale
    def on_ground(self, uv: np.ndarray) -> np.ndarray:
        H = self.result.H_img2court
        uv = np.atleast_2d(uv)
        w = uv @ H[2, :2] + H[2, 2]
        ref = court_to_image(np.array([[CENTER_X, NET_Y]]), self.result.H_court2img)[0]
        w_ref = ref @ H[2, :2] + H[2, 2]
        return (np.sign(w) == np.sign(w_ref)) & (np.abs(w) > 1e-12)

    # Expected ball diameter in px at image positions from the local court plane scale or NaN above the horizon
    def expected_diameter_px(self, uv: np.ndarray, step_m: float = 0.1) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, float))
        out = np.full(len(uv), np.nan)
        ok = self.on_ground(uv)
        if not ok.any():
            return out
        xy = image_to_court(uv[ok], self.result.H_img2court)
        near = (np.abs(xy[:, 0] - CENTER_X) < 40) & (np.abs(xy[:, 1] - COURT_LENGTH / 2) < 60)
        Hc = self.result.H_court2img
        dx = court_to_image(xy + [step_m, 0], Hc) - court_to_image(xy - [step_m, 0], Hc)
        dy = court_to_image(xy + [0, step_m], Hc) - court_to_image(xy - [0, step_m], Hc)
        # a sphere looks round from any angle so its size follows the least foreshortened court direction
        # which is the larger singular value of the court to image Jacobian rather than the area scale
        J = np.stack([dx, dy], axis=2) / (2 * step_m)
        d = self.ball_diameter_m * np.linalg.svd(J, compute_uv=False)[:, 0]
        d[~near] = np.nan
        out[np.flatnonzero(ok)] = d
        return out


# Projects the court plus margins into the image and extends it upward so a ball in the air stays inside
def build_roi_mask(H_court2img: np.ndarray, image_size: tuple[int, int], side_m: float, end_m: float,
                   up_px: float) -> np.ndarray:
    W, H = image_size
    rect = np.array([[-side_m, -end_m], [DOUBLES_WIDTH + side_m, -end_m],
                     [DOUBLES_WIDTH + side_m, COURT_LENGTH + end_m], [-side_m, COURT_LENGTH + end_m]])
    # sample the edges densely so parts behind the camera can be dropped without bending the outline
    t = np.linspace(0, 1, 50)[:, None]
    edge = np.vstack([rect[i] + t * (rect[(i + 1) % 4] - rect[i]) for i in range(4)])
    G = H_court2img
    w = edge @ G[2, :2] + G[2, 2]
    w_ref = np.array([CENTER_X, NET_Y]) @ G[2, :2] + G[2, 2]
    in_front = (np.sign(w) == np.sign(w_ref)) & (np.abs(w) > 1e-6 * abs(w_ref))
    uv = court_to_image(edge[in_front], G)
    uv = uv[np.all(np.isfinite(uv), axis=1)]
    mask = np.zeros((H, W), np.uint8)
    if len(uv) < 3:
        return mask + 255
    pts = np.vstack([uv, uv - [0, up_px]])
    pts = np.clip(pts, [-4 * W, -4 * H], [5 * W, 5 * H])
    hull = cv2.convexHull(np.round(pts).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


# Builds the prior from a Level 1 result or returns None when its homography is unusable
def prior_from_result(result: Level1Result, cfg: dict[str, Any]) -> CourtPrior | None:
    if result.H_img2court is None or result.H_court2img is None:
        return None
    if result.status == "auto_failed" and result.source != "manual":
        log.warning("%s Level 1 failed without a manual fallback so the court prior is off", result.clip_id)
        return None
    c = get(cfg, "court_prior")
    roi = build_roi_mask(result.H_court2img, result.image_size, c["side_margin_m"], c["end_margin_m"], c["up_px"])
    return CourtPrior(result, roi, float(c["ball_diameter_m"]))


# Loads the Level 1 result for a clip from the Level 1 outputs folder and builds the prior when enabled
def load_court_prior(clip_id: str, cfg: dict[str, Any], level1_dir: Path | None = None,
                     image_size: tuple[int, int] | None = None) -> CourtPrior | None:
    if not get(cfg, "court_prior.use"):
        return None
    path = (level1_dir or resolve_path(cfg, "level1_outputs_dir")) / f"{clip_id}.json"
    if not path.exists():
        log.info("%s has no Level 1 result at %s so the court prior is off", clip_id, path)
        return None
    result = load_level1(path)
    if image_size is not None and tuple(result.image_size) != tuple(image_size):
        log.warning("%s Level 1 image size %s differs from frames %s so the court prior is off",
                    clip_id, result.image_size, image_size)
        return None
    return prior_from_result(result, cfg)
