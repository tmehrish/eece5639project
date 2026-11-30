from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .config import get
from .court_model import COURT_LENGTH, DOUBLES_WIDTH, CourtModel


# Matrix from court meters to rectified image pixels and the rectified image size
def rect_geometry(cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    s = 100.0 / float(get(cfg, "rect.cm_per_px"))
    m = float(get(cfg, "rect.margin_m"))
    T = CourtModel().mask_transform(s, m)
    size = (int(np.ceil((DOUBLES_WIDTH + 2 * m) * s)), int(np.ceil((COURT_LENGTH + 2 * m) * s)))
    return T, size


# Warps a frame into a top down court aligned view and optionally draws the model lines on it
def rectify(img: np.ndarray, H_img2court: np.ndarray, cfg: dict[str, Any], draw_model: bool | None = None) -> np.ndarray:
    T, (w, h) = rect_geometry(cfg)
    out = cv2.warpPerspective(img, T @ H_img2court, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if draw_model is None:
        draw_model = bool(get(cfg, "rect.draw_model"))
    if draw_model:
        s = 100.0 / float(get(cfg, "rect.cm_per_px"))
        mask = CourtModel.from_config(cfg).model_mask(s, float(get(cfg, "rect.margin_m")))[:h, :w] > 0
        out[mask] = (0.4 * out[mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    return out
