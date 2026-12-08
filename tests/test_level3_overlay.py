from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from level2.io_schema import BallTrack
from level3.integration import PairCase, align_pair
from level3.io_schema import BounceEvent, BounceReference, BounceResult, ReferenceEvent
from level3 import overlay


SIZE = (640, 480)
FPS = 30.0


def _track(n: int, source: str) -> BallTrack:
    track = BallTrack.empty("clip", n, FPS, source=source)
    track.df.loc[:, "state"] = "detected"
    track.df.loc[:, "track_id"] = 0
    track.df.loc[:, ["x", "y"]] = (240, 300)
    track.df.loc[:, ["x_raw", "y_raw"]] = (140, 300)
    if source == "ground_truth":
        track.df.loc[:, ["x", "y", "x_raw", "y_raw"]] = (340, 300, 340, 300)
    track.validate()
    return track


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "frames"
    directory.mkdir()
    for frame in range(6):
        image = np.full((SIZE[1], SIZE[0], 3), (20 + 25 * frame, 20, 30), np.uint8)
        assert cv2.imwrite(str(directory / f"{frame:04}.png"), image)
    case = PairCase("clip", tmp_path / "tracker.csv", tmp_path / "oracle.csv",
                    tmp_path / "reference.json", "match", "dev", "real_video", 0, 2, SIZE,
                    frames_dir=directory, media_start_frame=0)
    tracker = _track(6, "tracker")
    tracker.df.loc[3, ["state", "x", "y", "x_raw", "y_raw"]] = (
        "predicted", 440, 300, np.nan, np.nan,
    )
    # Stale filtered coordinates on a none row must not become a visible ball.
    tracker.df.loc[4, ["state", "x_raw", "y_raw"]] = ("none", np.nan, np.nan)
    pair = align_pair(case, tracker, _track(3, "ground_truth"))
    reference = BounceReference("clip", FPS, 3, [ReferenceEvent(1.25, 1.25 / FPS)],
                                "match", "dev", "ground_truth")
    results = {
        key: BounceResult("clip", FPS, 3, "ground_truth" if key.startswith("reference_") else "tracker",
                          "no_bounce")
        for key in ("reference_baseline", "reference_piecewise", "tracker_baseline", "tracker_piecewise")
    }
    return pair, reference, results


def _decode(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS, abs=0.02)
        while True:
            ok, frame = capture.read()
            if not ok:
                return frames
            frames.append(frame)
    finally:
        capture.release()


def _source_video(path: Path, fps: float = FPS, n: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    try:
        assert writer.isOpened(), "test needs the same mp4v codec as overlay generation"
        for frame in range(n):
            writer.write(np.full((SIZE[1], SIZE[0], 3), (20 + 25 * frame, 20, 30), np.uint8))
    finally:
        writer.release()


def test_directory_overlay_uses_original_anchor_and_preserves_measurement_meaning(inputs, tmp_path):
    pair, reference, results = inputs
    before_tracker, before_oracle = pair.tracker.df.copy(deep=True), pair.oracle.df.copy(deep=True)
    path = overlay.write_pair_overlay(pair, reference, results, tmp_path / "overlay.mp4")
    frames = _decode(path)
    assert len(frames) == 3
    assert all(frame.shape == (480, 640, 3) for frame in frames)
    # The oracle begins at original frame2, not image0 or oracle row0's filename.
    for index, frame in enumerate(frames):
        np.testing.assert_allclose(frame[420, 30], (70 + 25 * index, 20, 30), atol=9)
    assert frames[0][300, 140, 1] > 180  # measured raw center, not filtered center
    assert frames[0][300, 249, 2] > 120  # separate filtered ring
    assert frames[0][300, 340, 0] > 170  # offline reference cross
    assert frames[1][300, 140, 1] < 60  # prediction does not fabricate a raw point
    assert frames[1][293, 440, 1] > 130  # prediction diamond
    assert frames[2][300, 249, 2] < 70  # none ignores stale filtered coordinates
    pd.testing.assert_frame_equal(pair.tracker.df, before_tracker)
    pd.testing.assert_frame_equal(pair.oracle.df, before_oracle)


def test_frame_names_do_not_override_explicit_media_anchor(inputs, tmp_path):
    pair, reference, results = inputs
    for path in sorted(pair.case.frames_dir.iterdir()):
        path.rename(path.with_name(f"{int(path.stem) + 900:04}.png"))
    frames = _decode(overlay.write_pair_overlay(pair, reference, results, tmp_path / "overlay.mp4"))
    np.testing.assert_allclose(frames[0][420, 30], (70, 20, 30), atol=9)


def test_missing_oracle_position_does_not_draw_reference_measurement(inputs):
    pair, reference, results = inputs
    pair.oracle.df.loc[1, ["state", "x_raw", "y_raw"]] = ("none", np.nan, np.nan)
    image = np.zeros((480, 640, 3), np.uint8)
    rendered = overlay._render_frame(image, pair, reference, results, 1)
    assert not rendered[289:312, 329:352].any()


def test_video_overlay_decodes_forward_to_declared_origin(inputs, tmp_path):
    pair, reference, results = inputs
    source = tmp_path / "source.mp4"
    _source_video(source)
    pair.case = replace(pair.case, frames_dir=None, video_path=source, media_start_frame=1)
    frames = _decode(overlay.write_pair_overlay(pair, reference, results, tmp_path / "overlay.mp4"))
    assert len(frames) == 3
    # Aligned original2 maps to decoded image1 because this media starts at1.
    np.testing.assert_allclose(frames[0][420, 30], (45, 20, 30), atol=12)


def test_fractional_candidates_are_rendered_at_correct_image_and_position(inputs):
    pair, reference, results = inputs
    event = BounceEvent(1.25, 1.25 / FPS, (540, 350), 100, 60)
    results["tracker_piecewise"] = BounceResult("clip", FPS, 3, "tracker", "bounce_detected", [event])
    image = np.zeros((480, 640, 3), np.uint8)
    first = overlay._render_frame(image, pair, reference, results, 0)
    active = overlay._render_frame(image, pair, reference, results, 1)
    assert not first[325:376, 515:566].any()
    assert active[325:376, 515:566].any()
    # The tracker-piecewise ring is radius23 at the supplied image coordinate.
    np.testing.assert_allclose(active[350, 563], overlay._EVENT_COLORS[3], atol=15)
    assert not image.any()


@pytest.mark.parametrize("defect", ["too_short", "gap", "corrupt", "wrong_size"])
def test_directory_failures_do_not_leave_partial_video(inputs, tmp_path, defect):
    pair, reference, results = inputs
    directory = pair.case.frames_dir
    if defect == "too_short":
        for index in (4, 5):
            (directory / f"{index:04}.png").unlink()
    elif defect == "gap":
        (directory / "0003.png").unlink()
    elif defect == "corrupt":
        (directory / "0003.png").write_bytes(b"not an image")
    else:
        assert cv2.imwrite(str(directory / "0003.png"), np.zeros((80, 120, 3), np.uint8))
    output = tmp_path / "overlay.mp4"
    with pytest.raises((ValueError, OSError)):
        overlay.write_pair_overlay(pair, reference, results, output)
    assert not output.exists()


@pytest.mark.parametrize("defect", ["wrong_fps", "too_short", "corrupt"])
def test_video_failures_are_explicit(inputs, tmp_path, defect):
    pair, reference, results = inputs
    source = tmp_path / "source.mp4"
    if defect == "corrupt":
        source.write_bytes(b"not a video")
    else:
        _source_video(source, fps=25 if defect == "wrong_fps" else FPS,
                      n=4 if defect == "too_short" else 6)
    pair.case = replace(pair.case, frames_dir=None, video_path=source)
    output = tmp_path / "overlay.mp4"
    with pytest.raises((ValueError, OSError)):
        overlay.write_pair_overlay(pair, reference, results, output)
    assert not output.exists()


def test_existing_output_is_never_overwritten(inputs, tmp_path):
    pair, reference, results = inputs
    output = tmp_path / "overlay.mp4"
    output.write_bytes(b"user content")
    with pytest.raises(FileExistsError):
        overlay.write_pair_overlay(pair, reference, results, output)
    assert output.read_bytes() == b"user content"


def test_unsupported_video_container_is_not_reported_as_success(inputs, tmp_path):
    pair, reference, results = inputs
    output = tmp_path / "overlay.not_a_video_container"
    with pytest.raises((OSError, cv2.error)):
        overlay.write_pair_overlay(pair, reference, results, output)
    assert not output.exists()


def test_short_encoded_output_fails_full_interval_validation(tmp_path):
    output = tmp_path / "short.mp4"
    _source_video(output, n=1)
    with pytest.raises(OSError, match="decoded frames"):
        overlay._validate_output(output, SIZE, 3, FPS)


def test_missing_media_or_late_origin_is_rejected(inputs, tmp_path):
    pair, reference, results = inputs
    with pytest.raises(ValueError, match="media_start_frame"):
        replace(pair.case, media_start_frame=None)
    for case in (replace(pair.case, frames_dir=None), replace(pair.case, media_start_frame=3)):
        pair.case = case
        with pytest.raises(ValueError):
            overlay.write_pair_overlay(pair, reference, results, tmp_path / "overlay.mp4")


def test_foreign_results_and_missing_conditions_are_rejected(inputs, tmp_path):
    pair, reference, results = inputs
    results["tracker_baseline"].source = "ground_truth"
    with pytest.raises(ValueError, match="result"):
        overlay.write_pair_overlay(pair, reference, results, tmp_path / "overlay.mp4")
    del results["tracker_baseline"]
    with pytest.raises(ValueError, match="four"):
        overlay.write_pair_overlay(pair, reference, results, tmp_path / "overlay.mp4")


def test_2997fps_source_cannot_be_treated_as_30fps(inputs, tmp_path):
    pair, reference, results = inputs
    source = tmp_path / "source2997.mp4"
    _source_video(source, fps=29.97)
    pair.case = replace(pair.case, frames_dir=None, video_path=source)
    output = tmp_path / "overlay.mp4"
    with pytest.raises(ValueError, match="FPS"):
        overlay.write_pair_overlay(pair, reference, results, output)
    assert not output.exists()
