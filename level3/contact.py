from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from .io_schema import BounceEvent, _finite, _integer, _load, _text


@dataclass(frozen=True)
class BallObservation:
    """Measured pixel-center extrema, not an area-derived ball size."""

    frame: int
    t_sec: float
    bbox_xyxy: tuple[float, float, float, float]
    track_id: int
    quality: str

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "frame", int(self.frame))
        object.__setattr__(self, "t_sec", float(self.t_sec))
        object.__setattr__(self, "bbox_xyxy", tuple(float(v) for v in self.bbox_xyxy))
        object.__setattr__(self, "track_id", int(self.track_id))

    def _validate(self) -> None:
        _integer(self.frame, "observation frame")
        _finite(self.t_sec, "observation t_sec", 0)
        _integer(self.track_id, "track_id")
        if self.quality not in ("clear", "blurred", "occluded", "uncertain"):
            raise ValueError("quality must be clear, blurred, occluded or uncertain")
        if not isinstance(self.bbox_xyxy, (tuple, list)) or len(self.bbox_xyxy) != 4:
            raise ValueError("bbox_xyxy must have four coordinates")
        for coordinate in self.bbox_xyxy:
            _finite(coordinate, "bbox_xyxy", 0)
        x0, y0, x1, y1 = self.bbox_xyxy
        if x0 >= x1 or y0 >= y1:
            raise ValueError("bbox_xyxy must have positive width and height")


@dataclass(frozen=True)
class BallMeasurements:
    clip_id: str
    fps: float
    n_frames: int
    image_size: tuple[int, int]
    source: str
    domain: str
    observations: tuple[BallObservation, ...]
    schema_version: str = "1.0"
    frame_space: str = "prediction"

    def __post_init__(self) -> None:
        self.validate()
        object.__setattr__(self, "fps", float(self.fps))
        object.__setattr__(self, "n_frames", int(self.n_frames))
        object.__setattr__(self, "image_size", tuple(int(v) for v in self.image_size))
        object.__setattr__(self, "observations", tuple(self.observations))

    def validate(self) -> None:
        _text(self.clip_id, "clip_id")
        _finite(self.fps, "fps")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        _integer(self.n_frames, "n_frames")
        if self.schema_version != "1.0":
            raise ValueError("unsupported measurement schema_version")
        if self.frame_space != "prediction":
            raise ValueError("frame_space must explicitly be prediction")
        if self.source not in ("manual", "segmentation", "synthetic_ground_truth"):
            raise ValueError("unsupported measurement source")
        if self.domain not in ("real_video", "synthetic_render"):
            raise ValueError("domain must be real_video or synthetic_render")
        if self.source == "synthetic_ground_truth" and self.domain != "synthetic_render":
            raise ValueError("synthetic_ground_truth cannot claim real_video")
        if not isinstance(self.image_size, (tuple, list)) or len(self.image_size) != 2:
            raise ValueError("image_size must contain width and height")
        for dimension in self.image_size:
            _integer(dimension, "image_size", 1)
        if not isinstance(self.observations, (tuple, list)):
            raise ValueError("observations must be a sequence of BallObservation")
        width, height = self.image_size
        previous_frame, previous_time = -1, -1.0
        for observation in self.observations:
            if not isinstance(observation, BallObservation):
                raise ValueError("observations must contain BallObservation values")
            observation._validate()
            if not previous_frame < observation.frame < self.n_frames:
                raise ValueError("observation frames must be unique, increasing and within n_frames")
            if observation.t_sec <= previous_time:
                raise ValueError("observation timestamps must be strictly increasing")
            _, _, x1, y1 = observation.bbox_xyxy
            if x1 > width - 1 or y1 > height - 1:
                raise ValueError("bbox_xyxy must lie within pixel-center image bounds")
            previous_frame, previous_time = observation.frame, observation.t_sec

    @classmethod
    def load(cls, path: str | Path) -> BallMeasurements:
        payload = _load(path)
        required = {"schema_version", "clip_id", "fps", "n_frames", "image_size",
                    "source", "domain", "frame_space", "observations"}
        if set(payload) != required:
            raise ValueError("measurement JSON must contain exactly the required metadata fields")
        rows = payload["observations"]
        if not isinstance(rows, list):
            raise ValueError("observations must be a JSON array")
        observation_keys = {"frame", "t_sec", "bbox_xyxy", "track_id", "quality"}
        for row in rows:
            if not isinstance(row, dict) or set(row) != observation_keys:
                raise ValueError("each observation must contain exactly the required observation fields")
        return cls(**{**payload, "observations": tuple(BallObservation(**row) for row in rows)})


@dataclass(frozen=True)
class ContactEstimate:
    status: str
    reason: str | None
    image_xy_px: tuple[float, float] | None
    radius_y_px: float | None
    support_frames: tuple[int, ...]
    method: str | None
    measurement_source: str | None


def estimate_contact_pixel(event: BounceEvent, measurements: BallMeasurements, *,
                           max_gap_frames: int = 1, center_tolerance_px: float = 5.0,
                           timestamp_tolerance_sec: float = 0.002) -> ContactEstimate:
    """Estimate ball bottom at the fitted center, conditional on measured size.

    This image-space approximation does not certify physical contact. Frame/time
    consistency is checked locally; nominal FPS does not replace measured seconds.
    """
    _integer(max_gap_frames, "max_gap_frames")
    _finite(center_tolerance_px, "center_tolerance_px", 0)
    _finite(timestamp_tolerance_sec, "timestamp_tolerance_sec", 0)
    if not isinstance(event, BounceEvent):
        raise ValueError("event must be a BounceEvent")
    if not isinstance(measurements, BallMeasurements):
        raise ValueError("measurements must be BallMeasurements")
    event.__post_init__()
    measurements.validate()

    def unknown(reason: str, support: tuple[int, ...] = ()) -> ContactEstimate:
        return ContactEstimate("unknown", reason, None, None, support, None, measurements.source)

    if not 0 <= event.frame <= measurements.n_frames - 1:
        return unknown("candidate_frame_out_of_range")
    width, height = measurements.image_size
    u, v = event.image_xy
    if not (0 <= u <= width - 1 and 0 <= v <= height - 1):
        return unknown("candidate_center_out_of_frame")

    rows = measurements.observations
    index = bisect_left(rows, event.frame, key=lambda row: row.frame)
    exact = index < len(rows) and rows[index].frame == event.frame
    if exact:
        support = (rows[index],)
    elif event.frame == math.floor(event.frame):
        return unknown("missing_exact_frame_measurement")
    elif index == 0 or index == len(rows):
        return unknown("missing_bracketing_measurements")
    else:
        support = (rows[index - 1], rows[index])
    support_frames = tuple(row.frame for row in support)
    if len(support) == 2:
        left, right = support
        if right.frame - left.frame > max_gap_frames:
            return unknown("measurement_frame_gap", support_frames)
        if left.track_id != right.track_id:
            return unknown("measurement_track_switch", support_frames)
    for row in support:
        if row.quality != "clear":
            return unknown("measurement_quality_not_clear", support_frames)
        x0, y0, x1, y1 = row.bbox_xyxy
        if x0 == 0 or y0 == 0 or x1 == width - 1 or y1 == height - 1:
            return unknown("measurement_box_clipped", support_frames)

    if exact:
        row = support[0]
        if abs(event.t_sec - row.t_sec) > timestamp_tolerance_sec:
            return unknown("candidate_timestamp_mismatch", support_frames)
        x0, y0, x1, y1 = row.bbox_xyxy
        center_x = x0 + (x1 - x0) / 2
        center_y = y0 + (y1 - y0) / 2
        radius = (y1 - y0) / 2
        method = "bbox_vertical_half_height"
    else:
        left, right = support
        frame_fraction = (event.frame - left.frame) / (right.frame - left.frame)
        expected_time = left.t_sec + frame_fraction * (right.t_sec - left.t_sec)
        if (not left.t_sec <= event.t_sec <= right.t_sec
                or abs(event.t_sec - expected_time) > timestamp_tolerance_sec):
            return unknown("candidate_timestamp_mismatch", support_frames)
        time_fraction = (event.t_sec - left.t_sec) / (right.t_sec - left.t_sec)
        lx0, ly0, lx1, ly1 = left.bbox_xyxy
        rx0, ry0, rx1, ry1 = right.bbox_xyxy
        left_x, left_y = lx0 + (lx1 - lx0) / 2, ly0 + (ly1 - ly0) / 2
        right_x, right_y = rx0 + (rx1 - rx0) / 2, ry0 + (ry1 - ry0) / 2
        center_x = left_x + time_fraction * (right_x - left_x)
        center_y = left_y + time_fraction * (right_y - left_y)
        left_radius, right_radius = (ly1 - ly0) / 2, (ry1 - ry0) / 2
        radius = left_radius + time_fraction * (right_radius - left_radius)
        method = "timestamp_interpolated_bbox_vertical_half_height"

    if math.hypot(center_x - u, center_y - v) > center_tolerance_px:
        return unknown("candidate_center_mismatch", support_frames)
    bottom = float(v + radius)
    if not math.isfinite(bottom) or not 0 <= bottom <= height - 1:
        return unknown("contact_pixel_out_of_frame", support_frames)
    return ContactEstimate("estimated", None, (float(u), bottom), float(radius),
                           support_frames, method, measurements.source)
