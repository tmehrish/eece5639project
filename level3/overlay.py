from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from level2.dataset import list_frames
from level2.io_schema import STATE_DETECTED, STATE_PREDICTED
from level2.viz import write_video

from .integration import AlignedPair
from .io_schema import BounceReference, BounceResult

_RESULT_KEYS = (
    "reference_baseline", "reference_piecewise", "tracker_baseline", "tracker_piecewise",
)
_RAW_COLOR = (0, 240, 0)
_FILTERED_COLOR = (0, 160, 255)
_PREDICTED_COLOR = (0, 240, 255)
_REFERENCE_COLOR = (255, 220, 0)
_EVENT_COLORS = ((255, 120, 255), (255, 180, 80), (100, 100, 255), (220, 80, 255))
_WHITE = (255, 255, 255)


def _same_fps(actual: float, expected: float) -> bool:
    # Accommodate codec rational/decimal metadata, not a different frame rate.
    return math.isfinite(actual) and actual > 0 and math.isclose(
        actual, expected, rel_tol=1e-5, abs_tol=0.001,
    )


def _check_image(image: np.ndarray | None, size: tuple[int, int], source: object) -> np.ndarray:
    if image is None:
        raise OSError(f"could not decode media frame {source}")
    if image.shape[:2] != (size[1], size[0]):
        raise ValueError(f"media frame {source} has size {image.shape[1::-1]}, expected {size}")
    return image


def _media_frames(pair: AlignedPair, offset: int, count: int) -> Iterator[np.ndarray]:
    case = pair.case
    if case.frames_dir is not None:
        paths = list_frames(case.frames_dir)
        if len(paths) < offset + count:
            raise ValueError("frame directory does not cover the full aligned interval")
        # Numeric names carry useful gap evidence, but never establish the origin.
        # Non-numeric names retain the existing dataset helper's declared ordering.
        if all(path.stem.isdecimal() for path in paths):
            numbers = [int(path.stem) for path in paths]
            if any(b != a + 1 for a, b in zip(numbers, numbers[1:])):
                raise ValueError("frame directory contains missing or misordered numeric frames")
        for path in paths[offset:offset + count]:
            yield _check_image(cv2.imread(str(path), cv2.IMREAD_COLOR), case.image_size, path)
        return

    capture = cv2.VideoCapture(str(case.video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"could not open source video {case.video_path}")
        if not _same_fps(float(capture.get(cv2.CAP_PROP_FPS)), pair.tracker.fps):
            raise ValueError("source video FPS does not match the aligned track")
        # Decode forward rather than trusting an approximate keyframe seek or count.
        for index in range(offset + count):
            ok, image = capture.read()
            if not ok:
                raise OSError(f"source video does not decode the full aligned interval at image {index}")
            if index >= offset:
                yield _check_image(image, case.image_size, index)
    finally:
        capture.release()


def _point(row: object, x: str, y: str) -> tuple[int, int] | None:
    coordinates = (float(row[x]), float(row[y]))
    if not all(math.isfinite(value) for value in coordinates):
        return None
    return tuple(int(round(value)) for value in coordinates)


def _render_frame(image: np.ndarray, pair: AlignedPair, reference: BounceReference,
                  results: dict[str, BounceResult], frame: int) -> np.ndarray:
    image = image.copy()
    tracker = pair.tracker.df.iloc[frame]
    oracle = pair.oracle.df.iloc[frame]
    original_start = pair.alignment["original_start_frame"]
    if tracker["state"] == STATE_DETECTED:
        raw = _point(tracker, "x_raw", "y_raw")
        filtered = _point(tracker, "x", "y")
        if filtered is not None:
            cv2.circle(image, filtered, 9, _FILTERED_COLOR, 1, cv2.LINE_AA)
        if raw is not None:
            cv2.circle(image, raw, 4, _RAW_COLOR, -1, cv2.LINE_AA)
    elif tracker["state"] == STATE_PREDICTED:
        predicted = _point(tracker, "x", "y")
        if predicted is not None:
            cv2.drawMarker(image, predicted, _PREDICTED_COLOR, cv2.MARKER_DIAMOND, 15, 2)
    if oracle["state"] == STATE_DETECTED:
        position = _point(oracle, "x_raw", "y_raw")
        if position is not None:
            cv2.drawMarker(image, position, _REFERENCE_COLOR, cv2.MARKER_CROSS, 17, 2)

    domain = "REAL VIDEO" if pair.case.domain == "real_video" else "SYNTHETIC RENDER"
    lines = [
        (f"{domain} | {pair.case.clip_id}", _WHITE),
        (f"original {original_start + frame} | aligned {frame} | t={tracker['t_sec']:.6f}s", _WHITE),
        (f"RAW measured=green dot | filtered=orange ring | predicted=yellow diamond ({tracker['state']})", _WHITE),
        ("OFFLINE REFERENCE position=cyan cross; not tracker input", _REFERENCE_COLOR),
    ]
    for index, key in enumerate(_RESULT_KEYS):
        result = results[key]
        active = [event for event in result.events if int(math.floor(event.frame + 0.5)) == frame]
        text = f"{key}: {result.status} ({len(result.events)} candidates)"
        if active:
            text = key + " CANDIDATE " + "; ".join(
                f"aligned={event.frame:.3f} original={original_start + event.frame:.3f} t={event.t_sec:.6f}s"
                for event in active
            )
            for event in active:
                center = tuple(int(round(value)) for value in event.image_xy)
                cv2.circle(image, center, 14 + index * 3, _EVENT_COLORS[index], 2, cv2.LINE_AA)
        lines.append((text, _EVENT_COLORS[index]))
    active_references = [event for event in reference.events if int(math.floor(event.frame + 0.5)) == frame]
    for event in active_references:
        lines.append((f"BOUNCE REFERENCE aligned={event.frame:.3f} original={original_start + event.frame:.3f} "
                      f"t={event.t_sec:.6f}s (not a predicted success)", _WHITE))
    lines.append(("Events shown on nearest image; candidates do not guarantee physical contact or in/out.", _WHITE))

    # Keep the decoded image dimensions and coordinate system unchanged.
    scale = min(0.48, max(0.16, image.shape[1] / 1900))
    text_size, baseline = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    spacing = max(10, text_size[1] + baseline + 6)
    for line_index, (text, color) in enumerate(lines):
        location = (6, (line_index + 1) * spacing + 2)
        shadow = (location[0] + 1, location[1] + 1)
        cv2.putText(image, text, shadow, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(image, text, location, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return image


def _validate_output(path: Path, size: tuple[int, int], count: int, fps: float) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise OSError("video encoder did not produce an output file")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or not _same_fps(float(capture.get(cv2.CAP_PROP_FPS)), fps):
            raise OSError("encoded overlay could not be opened at the expected FPS")
        decoded = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            _check_image(image, size, path)
            decoded += 1
        if decoded != count:
            raise OSError(f"encoded overlay has {decoded} decoded frames, expected {count}")
    finally:
        capture.release()


def write_pair_overlay(pair: AlignedPair, reference: BounceReference,
                       results: dict[str, BounceResult], output: Path) -> Path:
    """Render the complete aligned interval without resampling or inventing measurements."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    case = pair.case
    if (case.frames_dir is None) == (case.video_path is None) or case.media_start_frame is None:
        raise ValueError("overlay requires exactly one media source and explicit media_start_frame")
    if case.domain not in ("real_video", "synthetic_render"):
        raise ValueError("unsupported media domain")
    start = pair.alignment["original_start_frame"]
    count = len(pair.tracker.df)
    if (count <= 0 or len(pair.oracle.df) != count or pair.alignment["n_frames"] != count
            or pair.alignment["original_end_frame"] != start + count - 1):
        raise ValueError("inconsistent aligned interval")
    offset = start - case.media_start_frame
    if offset < 0:
        raise ValueError("media starts after the aligned interval")
    reference.validate()
    if (reference.clip_id != case.clip_id or reference.n_frames != count
            or reference.source != pair.oracle.source or reference.group_id != case.group_id
            or reference.split != case.split or not _same_fps(reference.fps, pair.tracker.fps)):
        raise ValueError("reference does not describe this aligned pair")
    if set(results) != set(_RESULT_KEYS):
        raise ValueError("overlay requires all four paired results")
    for key, result in results.items():
        result.validate()
        source = pair.oracle.source if key.startswith("reference_") else pair.tracker.source
        if (result.clip_id != case.clip_id or result.n_frames != count or result.source != source
                or not _same_fps(result.fps, pair.tracker.fps)):
            raise ValueError(f"result {key} does not describe this aligned pair")

    # First verify every relevant image before opening a writer. This avoids the
    # Level2 helper's unclosed writer when its input iterator raises mid-stream.
    for _ in _media_frames(pair, offset, count):
        pass
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the fresh destination, including against another writer racing us.
    with output.open("xb"):
        pass
    try:
        frames = (_render_frame(image, pair, reference, results, index)
                  for index, image in enumerate(_media_frames(pair, offset, count)))
        write_video(frames, output, pair.tracker.fps)
        _validate_output(output, case.image_size, count, pair.tracker.fps)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return output
