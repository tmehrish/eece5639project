from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from level2.io_schema import BallTrack
from level3.track_input import track_frame_directory


def _frames(path, n=18, first=0):
    path.mkdir(parents=True)
    points = []
    for index in range(n):
        image = np.zeros((128, 192, 3), np.uint8)
        point = (20 + 8 * index, 70)
        cv2.circle(image, point, 3, (60, 225, 210), -1)
        assert cv2.imwrite(str(path / f"{first + index:04d}.png"), image)
        points.append(point)
    return np.asarray(points, float)


def test_real_detector_runs_on_pixels_without_reading_labels(tmp_path):
    directory = tmp_path / "frames"
    truth = _frames(directory, first=2)
    (directory / "Label.csv").write_text("not an annotation file; inference must not read this")
    artifact = track_frame_directory(directory, tmp_path / "tracker", clip_id="game1_Clip1",
                                     fps=30, domain="synthetic_render", expected_image_size=(192, 128))
    track = BallTrack.load(artifact.track_path)
    frames, measured = track.raw_points()
    error = np.linalg.norm(measured - truth[frames], axis=1)
    assert len(frames) / len(truth) > 0.8
    assert np.mean(error) < 2
    assert track.source == "tracker"
    assert artifact.media_start_frame == 2
    provenance = json.loads(artifact.provenance_path.read_text())
    assert provenance["domain"] == "synthetic_render"
    assert provenance["court_prior"] is False
    assert provenance["n_frames"] == len(truth)
    assert len(provenance["input_files"]) == len(truth)


def test_missing_source_frame_is_not_compressed_into_a_new_timeline(tmp_path):
    directory = tmp_path / "frames"
    _frames(directory)
    (directory / "0007.png").unlink()
    output = tmp_path / "tracker"
    with pytest.raises(ValueError, match="contiguous"):
        track_frame_directory(directory, output, clip_id="clip", fps=30, domain="synthetic_render")
    assert not output.exists()


def test_renamed_frames_need_explicit_original_origin(tmp_path):
    directory = tmp_path / "frames"
    _frames(directory)
    for path in list(directory.glob("*.png")):
        path.rename(path.with_name("frame_" + path.name))
    with pytest.raises(ValueError, match="explicit media_start_frame"):
        track_frame_directory(directory, tmp_path / "tracker", clip_id="clip", fps=30,
                              domain="synthetic_render")


def test_bad_image_size_does_not_create_tracking_output(tmp_path):
    directory = tmp_path / "frames"
    _frames(directory)
    output = tmp_path / "tracker"
    with pytest.raises(ValueError, match="annotation size"):
        track_frame_directory(directory, output, clip_id="clip", fps=30,
                              domain="synthetic_render", expected_image_size=(384, 256))
    assert not output.exists()


def test_existing_tracker_results_are_preserved(tmp_path):
    output = tmp_path / "tracker"
    output.mkdir()
    important = output / "track.csv"
    important.write_text("keep original")
    with pytest.raises(FileExistsError, match="overwrite"):
        track_frame_directory(tmp_path / "not_read", output, clip_id="clip", fps=30,
                              domain="synthetic_render")
    assert important.read_text() == "keep original"
