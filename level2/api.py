from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, resolve_path
from .io_schema import BallTrack

# What Level 3 needs from Level 2 without touching the tracker code.
# Use raw_points for bounce fitting since the filtered x y round off the bounce.


# Path of the tracker output for a clip such as game7_Clip1 or of the ground truth export
def ball_track_path(clip_id: str, ground_truth: bool = False, cfg: dict[str, Any] | None = None) -> Path:
    base = resolve_path(cfg or load_config(), "outputs_dir")
    return (base / "ground_truth" if ground_truth else base) / f"{clip_id}.csv"


# Parses a Level 2 track file
def load_ball_track(path_or_clip_id: str | Path, ground_truth: bool = False) -> BallTrack:
    p = Path(path_or_clip_id)
    if p.suffix != ".csv":
        p = ball_track_path(str(path_or_clip_id), ground_truth)
    return BallTrack.load(p)


# Frame numbers and raw image detections of the ball for one track
def raw_points(track: BallTrack) -> tuple[np.ndarray, np.ndarray]:
    return track.raw_points()
