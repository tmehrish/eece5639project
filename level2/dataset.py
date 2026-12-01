from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

from level1.annotate_corners import clip_id_for, clips_for_games
from level1.background import list_frames

log = logging.getLogger(__name__)

VIS_NONE, VIS_EASY, VIS_HARD, VIS_OCCLUDED = 0, 1, 2, 3
STATUS_FLYING, STATUS_HIT, STATUS_BOUNCE = 0, 1, 2
LABEL_COLUMNS = ["frame", "file", "visibility", "x", "y", "status"]

__all__ = ["clip_id_for", "clips_for_games", "list_frames", "load_labels", "iter_frames", "clips_for_game_names"]


# Lists clip folders for game folder names such as game7 using the Level 1 helper and skips missing games
def clips_for_game_names(root: Path, games: list[str]) -> list[Path]:
    nums = [int(g.lower().replace("game", "")) for g in games]
    have = [n for n in nums if (Path(root) / f"game{n}").is_dir()]
    if len(have) < len(nums):
        log.warning("missing game folders %s under %s", sorted(set(nums) - set(have)), root)
    return clips_for_games(Path(root), have)


# Yields the frames of a clip folder in order as BGR images
def iter_frames(clip_dir: str | Path) -> Iterator[np.ndarray]:
    for p in list_frames(clip_dir):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"could not read frame {p}")
        yield img


# Reads a TrackNet Label.csv with frame indices that follow the frame file order and NaN where there is no ball
def load_labels(clip_dir: str | Path, csv_path: str | Path | None = None) -> pd.DataFrame:
    clip_dir = Path(clip_dir)
    df = pd.read_csv(csv_path or clip_dir / "Label.csv")
    df.columns = [c.strip().lower().replace("_", " ").replace("-", " ") for c in df.columns]
    df = df.rename(columns={"file name": "file", "filename": "file", "x coordinate": "x",
                            "y coordinate": "y", "trajectory pattern": "status"})
    missing = {"file", "visibility", "x", "y"} - set(df.columns)
    if missing:
        raise ValueError(f"{clip_dir} Label.csv has columns {list(df.columns)} and is missing {missing}")
    df["file"] = df["file"].astype(str).str.strip()
    for c in ("visibility", "x", "y", "status"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "status" not in df.columns:
        df["status"] = np.nan
    df["visibility"] = df["visibility"].fillna(0).astype(int)
    df.loc[df["visibility"] == VIS_NONE, ["x", "y"]] = np.nan
    index = {p.name: i for i, p in enumerate(list_frames(clip_dir))}
    df["frame"] = df["file"].map(index)
    if df["frame"].isna().any():
        bad = df.loc[df["frame"].isna(), "file"].head(3).tolist()
        raise ValueError(f"{clip_dir} has labels for missing frames such as {bad}")
    df["frame"] = df["frame"].astype(int)
    return df[LABEL_COLUMNS].sort_values("frame").reset_index(drop=True)
