from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from level2.io_schema import BallTrack

from .io_schema import SCHEMA_VERSION


_REQUIRED_FIELDS = {
    "clip_id", "tracker", "oracle", "reference", "group_id", "split", "domain",
    "tracker_start_frame", "oracle_start_frame", "image_size",
}
_PATH_FIELDS = ("tracker", "oracle", "reference", "frames_dir", "video_path", "provenance")
_OPTIONAL_FIELDS = {"frames_dir", "video_path", "media_start_frame", "provenance"}


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _path_text(value: Any, name: str) -> None:
    if (not isinstance(value, str) or not value.strip()
            or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError(f"{name} must be a nonempty path without control characters")


@dataclass(frozen=True)
class PairCase:
    clip_id: str
    tracker: Path
    oracle: Path
    reference: Path
    group_id: str
    split: str
    domain: str
    tracker_start_frame: int
    oracle_start_frame: int
    image_size: tuple[int, int]
    frames_dir: Path | None = None
    video_path: Path | None = None
    media_start_frame: int | None = None
    provenance: Path | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.clip_id, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.clip_id) is None):
            raise ValueError("unsafe clip_id; use letters, digits, dots, underscores or hyphens")
        if not isinstance(self.group_id, str) or not self.group_id.strip():
            raise ValueError("group_id must be a nonempty string")
        if self.split not in ("dev", "eval"):
            raise ValueError("split must be dev or eval")
        if self.domain not in ("real_video", "synthetic_render"):
            raise ValueError("domain must be real_video or synthetic_render")
        _integer(self.tracker_start_frame, "tracker_start_frame")
        _integer(self.oracle_start_frame, "oracle_start_frame")
        if not isinstance(self.image_size, tuple) or len(self.image_size) != 2:
            raise ValueError("image_size must be a (width, height) tuple")
        for dimension in self.image_size:
            _integer(dimension, "image_size dimension", 1)
        for name in _PATH_FIELDS:
            value = getattr(self, name)
            if value is None and name in _OPTIONAL_FIELDS:
                continue
            if not isinstance(value, Path):
                raise ValueError(f"{name} must be a Path")
            _path_text(str(value), name)
        if self.frames_dir is not None and self.video_path is not None:
            raise ValueError("at most one of frames_dir and video_path may be supplied")
        has_media = self.frames_dir is not None or self.video_path is not None
        if has_media and self.media_start_frame is None:
            raise ValueError("media_start_frame is required when a media path is supplied")
        if self.media_start_frame is not None:
            _integer(self.media_start_frame, "media_start_frame")


@dataclass
class AlignedPair:
    case: PairCase
    tracker: BallTrack
    oracle: BallTrack
    alignment: dict[str, Any]


def _validate_cases(cases: list[PairCase]) -> None:
    seen: set[str] = set()
    groups: dict[str, str] = {}
    for case in cases:
        if not isinstance(case, PairCase):
            raise ValueError("cases must contain PairCase values")
        case.__post_init__()
        if case.clip_id in seen:
            raise ValueError(f"duplicate clip_id {case.clip_id}")
        if case.group_id in groups and groups[case.group_id] != case.split:
            raise ValueError(f"group {case.group_id} occurs in both dev and eval splits")
        seen.add(case.clip_id)
        groups[case.group_id] = case.split


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON value {value}")


def load_pair_manifest(path: str | Path) -> list[PairCase]:
    """Load declarations only; absent data in an unselected split is permitted."""
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported paired manifest schema version")
    if set(payload) != {"schema_version", "cases"}:
        raise ValueError("paired manifest needs only schema_version and cases")
    if not isinstance(payload["cases"], list):
        raise ValueError("paired manifest cases must be a list")
    cases = []
    for row in payload["cases"]:
        if not isinstance(row, dict) or not _REQUIRED_FIELDS <= row.keys():
            raise ValueError("each paired manifest case needs " + ", ".join(sorted(_REQUIRED_FIELDS)))
        if row.keys() - (_REQUIRED_FIELDS | _OPTIONAL_FIELDS):
            raise ValueError("unknown paired manifest case fields")
        fields = dict(row)
        for name in _PATH_FIELDS:
            value = fields.get(name)
            if value is None and name in _OPTIONAL_FIELDS:
                continue
            _path_text(value, name)
            fields[name] = (path.parent / value).resolve()
        size = fields["image_size"]
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError("image_size must be [width, height]")
        fields["image_size"] = tuple(size)
        cases.append(PairCase(**fields))
    _validate_cases(cases)
    return cases


def save_pair_manifest(cases: list[PairCase], path: Path) -> Path:
    """Save a fresh manifest without opening any of its declared inputs."""
    _validate_cases(cases)
    path = Path(path)
    base = path.parent.resolve()
    rows = []
    for case in cases:
        row: dict[str, Any] = {
            "clip_id": case.clip_id, "group_id": case.group_id,
            "split": case.split, "domain": case.domain,
            "tracker_start_frame": int(case.tracker_start_frame),
            "oracle_start_frame": int(case.oracle_start_frame),
            "image_size": [int(value) for value in case.image_size],
        }
        for name in _PATH_FIELDS:
            value = getattr(case, name)
            if value is not None:
                row[name] = os.path.relpath(value.resolve(), base)
        if case.media_start_frame is not None:
            row["media_start_frame"] = int(case.media_start_frame)
        rows.append(row)
    text = json.dumps({"schema_version": SCHEMA_VERSION, "cases": rows},
                      indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also refuses a concurrently created manifest.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _validate_track(track: BallTrack, name: str) -> np.ndarray:
    # Validate the complete table before selecting a suffix, including unused rows.
    track.validate()
    if isinstance(track.fps, bool) or not isinstance(track.fps, Real) or not math.isfinite(track.fps) or track.fps <= 0:
        raise ValueError(f"{name} fps must be finite and positive")
    if not len(track.df):
        raise ValueError(f"{name} track must not be empty")
    times = track.df["t_sec"].to_numpy(dtype=float)
    if not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) <= 0):
        raise ValueError(f"{name} timestamps must be finite, nonnegative and strictly increasing")
    return times


def align_pair(case: PairCase, tracker: BallTrack, oracle: BallTrack,
               timestamp_tolerance_sec: float = 0.002) -> AlignedPair:
    """Align declared original frames, not filenames or a convenient intersection."""
    case.__post_init__()
    if (isinstance(timestamp_tolerance_sec, bool)
            or not isinstance(timestamp_tolerance_sec, Real)
            or not math.isfinite(timestamp_tolerance_sec) or timestamp_tolerance_sec < 0):
        raise ValueError("timestamp_tolerance_sec must be finite and nonnegative")
    if tracker.source != "tracker":
        raise ValueError("tracker source must be exactly 'tracker'")
    allowed_oracle_sources = ("ground_truth",) if case.domain == "real_video" else ("ground_truth", "synthetic")
    if oracle.source not in allowed_oracle_sources:
        raise ValueError(f"oracle source is inconsistent with {case.domain}")
    if tracker.clip_id != case.clip_id or oracle.clip_id != case.clip_id:
        raise ValueError("tracker and oracle clip IDs must equal the paired case clip_id")
    tracker_times = _validate_track(tracker, "tracker")
    oracle_times = _validate_track(oracle, "oracle")
    if tracker.fps != oracle.fps:
        raise ValueError("tracker and oracle fps must be equal")
    start = int(case.oracle_start_frame)
    end = start + len(oracle.df) - 1
    slice_start = start - int(case.tracker_start_frame)
    slice_end = slice_start + len(oracle.df)
    if slice_start < 0 or slice_end > len(tracker.df):
        raise ValueError("tracker must cover the entire oracle original-frame span "
                         f"[{start}, {end}]")
    tracker_origin = float(tracker_times[slice_start])
    oracle_origin = float(oracle_times[0])
    aligned_times = tracker_times[slice_start:slice_end] - tracker_origin + oracle_origin
    max_difference = float(np.max(np.abs(aligned_times - oracle_times)))
    if max_difference > timestamp_tolerance_sec:
        raise ValueError("aligned timestamp difference "
                         f"{max_difference:.9g}s exceeds tolerance {timestamp_tolerance_sec:.9g}s")
    frame = tracker.df.iloc[slice_start:slice_end].copy(deep=True).reset_index(drop=True)
    frame["frame"] = np.arange(len(frame))
    frame["t_sec"] = aligned_times
    aligned_tracker = replace(tracker, df=frame)
    alignment = {
        "clip_id": case.clip_id, "domain": case.domain,
        "tracker_source": tracker.source, "oracle_source": oracle.source,
        "original_start_frame": start, "original_end_frame": end,
        "n_frames": len(oracle.df), "tracker_slice_start": slice_start,
        "tracker_time_origin_sec": tracker_origin,
        "oracle_time_origin_sec": oracle_origin,
        "max_timestamp_difference_sec": max_difference,
        "timestamp_tolerance_sec": float(timestamp_tolerance_sec),
    }
    return AlignedPair(case, aligned_tracker, oracle, alignment)
