from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import get

log = logging.getLogger(__name__)

FRAME_EXTS = (".jpg", ".jpeg", ".png")


# Median background image with the frames it used and the static camera check
@dataclass
class BackgroundResult:
    image: np.ndarray
    frame_paths: list[Path]
    static_check: bool
    max_mean_abs_diff: float


# Lists the frame files of a clip folder in order
def list_frames(clip_dir: str | Path) -> list[Path]:
    clip_dir = Path(clip_dir)
    frames = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in FRAME_EXTS)
    if not frames:
        raise FileNotFoundError(f"no frames found in {clip_dir}")
    return frames


# Picks n items spread evenly from first to last or all of them if there are fewer
def sample_evenly(items: list, n: int) -> list:
    if n >= len(items):
        return list(items)
    idx = np.round(np.linspace(0, len(items) - 1, n)).astype(int)
    return [items[i] for i in idx]


# Per pixel median of BGR frames plus the largest mean gray level difference to it
def median_background(frames: list[np.ndarray], cut_threshold: float) -> tuple[np.ndarray, bool, float]:
    stack = np.stack(frames, axis=0)
    bg = np.median(stack, axis=0).astype(np.uint8)
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diffs = [
        float(np.mean(np.abs(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) - bg_gray)))
        for f in frames
    ]
    worst = max(diffs)
    return bg, worst <= cut_threshold, worst


# Computes the median background of a clip folder using the bg config settings
def compute_background(clip_dir: str | Path, cfg: dict[str, Any]) -> BackgroundResult:
    all_frames = list_frames(clip_dir)
    n, n_min = int(get(cfg, "bg.num_frames")), int(get(cfg, "bg.min_frames"))
    if len(all_frames) < n_min:
        log.warning("%s has only %d frames which is below the minimum of %d so using all", clip_dir, len(all_frames), n_min)
        chosen = all_frames
    else:
        chosen = sample_evenly(all_frames, n)
    imgs = []
    for p in chosen:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise IOError(f"could not read frame {p}")
        imgs.append(im)
    bg, static_ok, worst = median_background(imgs, float(get(cfg, "bg.cut_threshold")))
    if not static_ok:
        log.warning("%s may contain a camera cut since the mean frame difference %.1f exceeds the cut threshold",
                    clip_dir, worst)
    return BackgroundResult(bg, chosen, static_ok, worst)
