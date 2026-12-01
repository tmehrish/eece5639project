from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .io_schema import STATE_DETECTED, STATE_PREDICTED, BallTrack

GREEN, ORANGE, RED, WHITE = (0, 220, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255)


# Draws the recent track as a fading tail with a green circle when detected and orange when predicted
def draw_ball(frame: np.ndarray, track: BallTrack, f: int, tail: int = 12,
              gt_xy: tuple[float, float] | None = None, roi: np.ndarray | None = None) -> np.ndarray:
    img = frame.copy()
    if roi is not None:
        edges = cv2.morphologyEx(roi, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        img[edges] = (255, 200, 0)
    seg = track.df.iloc[max(0, f - tail): f + 1]
    prev = None
    for k, (st, x, y) in enumerate(seg[["state", "x", "y"]].itertuples(index=False)):
        if st in (STATE_DETECTED, STATE_PREDICTED):
            p = (int(round(x)), int(round(y)))
            if prev is not None:
                a = (k + 1) / len(seg)
                cv2.line(img, prev, p, tuple(int(c * a) for c in GREEN), 2, cv2.LINE_AA)
            prev = p
        else:
            prev = None
    r = track.df.iloc[f]
    if r["state"] != "none":
        cv2.circle(img, (int(round(r["x"])), int(round(r["y"]))), 9,
                   GREEN if r["state"] == STATE_DETECTED else ORANGE, 2, cv2.LINE_AA)
    if gt_xy is not None and np.all(np.isfinite(gt_xy)):
        cv2.drawMarker(img, (int(round(gt_xy[0])), int(round(gt_xy[1]))), RED, cv2.MARKER_CROSS, 10, 1)
    cv2.rectangle(img, (10, 10), (330, 52), (20, 20, 20), -1)
    cv2.putText(img, f"frame {f}  {r['state']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2, cv2.LINE_AA)
    return img


# Writes frames to an mp4 file
def write_video(frames: Iterable[np.ndarray], path: str | Path, fps: float) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for img in frames:
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(img)
    if writer is not None:
        writer.release()
    return path
