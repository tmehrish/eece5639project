from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0"
SOURCES = ("tracker", "ground_truth", "synthetic")

STATE_DETECTED = "detected"
STATE_PREDICTED = "predicted"
STATE_NONE = "none"
STATES = (STATE_DETECTED, STATE_PREDICTED, STATE_NONE)

# frame and time then filtered Kalman position then the matched raw detection which Level 3 should fit
# then the state and track id then filtered velocity in px/s and position variance in px^2 and detector score
COLUMNS = ["frame", "t_sec", "x", "y", "x_raw", "y_raw", "state", "track_id",
           "vx", "vy", "var_x", "var_y", "score"]


# One clip's Level 2 output with one row per frame in image pixels
@dataclass
class BallTrack:
    clip_id: str
    fps: float
    df: pd.DataFrame
    source: str = "tracker"
    court_prior: bool = False
    config_hash: str | None = None
    git_commit: str | None = None
    schema_version: str = SCHEMA_VERSION

    # Validates the source and the table
    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES} but got {self.source}")
        self.fps = float(self.fps)
        self.validate()

    # Returns an empty track of n frames where every frame has no ball
    @classmethod
    def empty(cls, clip_id: str, n_frames: int, fps: float, source: str = "tracker", **meta: Any) -> "BallTrack":
        df = pd.DataFrame({c: np.full(n_frames, np.nan) for c in COLUMNS})
        df["frame"] = np.arange(n_frames)
        df["t_sec"] = df["frame"] / float(fps)
        df["state"] = STATE_NONE
        df["track_id"] = -1
        return cls(clip_id, fps, df, source, **meta)

    # Checks column order and one row per frame and that each state has the right fields filled
    def validate(self) -> None:
        df = self.df
        if list(df.columns) != COLUMNS:
            raise ValueError(f"columns {list(df.columns)} differ from {COLUMNS}")
        if not np.array_equal(df["frame"].to_numpy(), np.arange(len(df))):
            raise ValueError("there must be exactly one row per frame numbered from 0")
        bad = set(df["state"]) - set(STATES)
        if bad:
            raise ValueError(f"unknown states {bad}")
        det = (df["state"] == STATE_DETECTED).to_numpy()
        none = (df["state"] == STATE_NONE).to_numpy()
        raw_ok = df[["x_raw", "y_raw"]].notna().all(axis=1).to_numpy()
        raw_any = df[["x_raw", "y_raw"]].notna().any(axis=1).to_numpy()
        if not raw_ok[det].all():
            raise ValueError("detected rows need x_raw and y_raw")
        if raw_any[~det].any():
            raise ValueError("x_raw and y_raw must be NaN unless the state is detected")
        if df.loc[~none, ["x", "y"]].isna().any().any():
            raise ValueError("detected and predicted rows need x and y")

    # Returns frame numbers and raw detections for the detected frames which is what bounce fitting should use
    def raw_points(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.df[self.df["state"] == STATE_DETECTED]
        return d["frame"].to_numpy(), d[["x_raw", "y_raw"]].to_numpy()

    # Returns the metadata dict written to the first line of the file
    def meta(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "clip_id": self.clip_id, "fps": self.fps,
                "source": self.source, "court_prior": self.court_prior,
                "config_hash": self.config_hash, "git_commit": self.git_commit}

    # Writes a CSV whose first line is a comment holding the metadata as JSON
    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            f.write("# " + json.dumps(self.meta()) + "\n")
            self.df.to_csv(f, index=False, float_format="%.3f")
        return path

    # Reads a track file and rejects other schema versions
    @classmethod
    def load(cls, path: str | Path) -> "BallTrack":
        with open(path) as f:
            first = f.readline()
        if not first.startswith("# "):
            raise ValueError(f"{path} has no metadata line")
        meta = json.loads(first[2:])
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {meta.get('schema_version')}")
        df = pd.read_csv(path, comment="#")
        df["state"] = df["state"].astype(str)
        df["track_id"] = df["track_id"].astype(int)
        return cls(meta["clip_id"], meta["fps"], df[COLUMNS], meta["source"], bool(meta.get("court_prior")),
                   meta.get("config_hash"), meta.get("git_commit"), meta["schema_version"])


# Builds a track from TrackNet labels so Level 3 can develop before the tracker is finished
def track_from_labels(clip_id: str, labels: pd.DataFrame, fps: float, n_frames: int | None = None,
                      source: str = "ground_truth") -> BallTrack:
    n = int(n_frames if n_frames is not None else labels["frame"].max() + 1)
    t = BallTrack.empty(clip_id, n, fps, source)
    vis = labels[labels["x"].notna() & (labels["frame"] < n)]
    idx = vis["frame"].to_numpy()
    xy = vis[["x", "y"]].to_numpy(float)
    t.df.loc[idx, ["x", "y"]] = xy
    t.df.loc[idx, ["x_raw", "y_raw"]] = xy
    t.df.loc[idx, "state"] = STATE_DETECTED
    t.df.loc[idx, "track_id"] = 0
    t.df.loc[idx, ["var_x", "var_y", "score"]] = [0.0, 0.0, 1.0]
    t.validate()
    return t
