from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
SOURCES = ("tracker", "ground_truth", "synthetic")
STATUSES = ("bounce_detected", "no_bounce", "unknown")


def _finite(value: Any, name: str, minimum: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _common(clip_id: str, fps: float, n_frames: int, source: str, schema_version: str) -> None:
    _text(clip_id, "clip_id")
    _finite(fps, "fps")
    if fps <= 0:
        raise ValueError("fps must be positive")
    _integer(n_frames, "n_frames")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {schema_version!r}")


def _event_range(event: ReferenceEvent | BounceEvent, n_frames: int) -> None:
    event.__post_init__()
    if not 0 <= event.frame <= n_frames - 1:
        raise ValueError("event frame must lie within the clip's frame range")


def _save(path: str | Path, payload: dict[str, Any]) -> Path:
    # Serialize first so invalid data cannot truncate an existing file.
    text = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite JSON value {value}")


def _load(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(payload, dict):
        raise ValueError("schema JSON must be an object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {payload.get('schema_version')!r}")
    return payload


@dataclass(frozen=True)
class BounceEvent:
    frame: float
    t_sec: float
    image_xy: tuple[float, float]
    velocity_change_px_s: float
    turn_deg: float

    def __post_init__(self) -> None:
        _finite(self.frame, "frame", 0)
        _finite(self.t_sec, "t_sec", 0)
        if not isinstance(self.image_xy, (tuple, list)) or len(self.image_xy) != 2:
            raise ValueError("image_xy must have two coordinates")
        for coordinate in self.image_xy:
            _finite(coordinate, "image_xy")
        object.__setattr__(self, "image_xy", tuple(self.image_xy))
        _finite(self.velocity_change_px_s, "velocity_change_px_s", 0)
        _finite(self.turn_deg, "turn_deg", 0)
        if self.turn_deg > 180:
            raise ValueError("turn_deg must be <= 180")


@dataclass
class BounceResult:
    clip_id: str
    fps: float
    n_frames: int
    source: str
    status: str
    events: list[BounceEvent] = field(default_factory=list)
    reason: str | None = None
    n_detected: int = 0
    evaluated_frame_range: tuple[int, int] | None = None
    method: str = "velocity_change_baseline"
    config_hash: str | None = None
    git_commit: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _common(self.clip_id, self.fps, self.n_frames, self.source, self.schema_version)
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if not isinstance(self.events, list) or any(not isinstance(e, BounceEvent) for e in self.events):
            raise ValueError("events must be a list of BounceEvent")
        if (self.status == "bounce_detected") != bool(self.events):
            raise ValueError("bounce_detected requires events; no_bounce/unknown must have none")
        for event in self.events:
            _event_range(event, self.n_frames)
        _integer(self.n_detected, "n_detected")
        if self.n_detected > self.n_frames:
            raise ValueError("n_detected cannot exceed n_frames")
        if self.evaluated_frame_range is not None:
            bounds = self.evaluated_frame_range
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError("evaluated_frame_range must have two frame indices")
            for bound in bounds:
                _integer(bound, "evaluated_frame_range")
            if not 0 <= bounds[0] <= bounds[1] < self.n_frames:
                raise ValueError("evaluated_frame_range must lie within the clip")
            self.evaluated_frame_range = tuple(bounds)
        _text(self.method, "method")
        for name in ("reason", "config_hash", "git_commit"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a string or null")

    def save(self, path: str | Path) -> Path:
        self.validate()
        return _save(path, asdict(self))

    @classmethod
    def load(cls, path: str | Path) -> BounceResult:
        payload = _load(path)
        try:
            payload["events"] = [BounceEvent(**event) for event in payload.get("events", [])]
            return cls(**payload)
        except (TypeError, KeyError) as exc:
            raise ValueError(f"invalid bounce result: {exc}") from exc


@dataclass(frozen=True)
class ReferenceEvent:
    frame: float
    t_sec: float

    def __post_init__(self) -> None:
        _finite(self.frame, "frame", 0)
        _finite(self.t_sec, "t_sec", 0)


@dataclass
class BounceReference:
    clip_id: str
    fps: float
    n_frames: int
    events: list[ReferenceEvent]
    group_id: str
    split: str
    source: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _common(self.clip_id, self.fps, self.n_frames, self.source, self.schema_version)
        _text(self.group_id, "group_id")
        if self.split not in ("dev", "eval"):
            raise ValueError("split must be dev or eval")
        if not isinstance(self.events, list) or any(not isinstance(e, ReferenceEvent) for e in self.events):
            raise ValueError("events must be a list of ReferenceEvent")
        for event in self.events:
            _event_range(event, self.n_frames)

    def save(self, path: str | Path) -> Path:
        self.validate()
        return _save(path, asdict(self))

    @classmethod
    def load(cls, path: str | Path) -> BounceReference:
        payload = _load(path)
        try:
            payload["events"] = [ReferenceEvent(**event) for event in payload["events"]]
            return cls(**payload)
        except (TypeError, KeyError) as exc:
            raise ValueError(f"invalid bounce reference: {exc}") from exc
