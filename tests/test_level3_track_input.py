from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import cv2
import numpy as np
import pytest
import yaml

from level1.court_model import COURT_LENGTH, DOUBLES_WIDTH
from level1.io_schema import Level1Result
from level2.config import load_config
from level2.io_schema import BallTrack
import level3.track_input as track_input
from level3.track_input import track_frame_directory


def _frames(path, n=18, first=0, y=70):
    path.mkdir(parents=True)
    points = []
    for index in range(n):
        image = np.zeros((128, 192, 3), np.uint8)
        point = (20 + 8 * index, y)
        cv2.circle(image, point, 3, (60, 225, 210), -1)
        assert cv2.imwrite(str(path / f"{first + index:04d}.png"), image)
        points.append(point)
    return np.asarray(points, float)


def _tracker_config(path, prior_settings):
    cfg = load_config()
    if prior_settings == "omitted":
        del cfg["court_prior"]
    else:
        cfg["court_prior"] = prior_settings
    path.write_text(yaml.safe_dump(cfg))
    return path


def _court_result(path, *, usable=True):
    H = np.diag([DOUBLES_WIDTH / 192, COURT_LENGTH / 128, 1.0]) if usable else None
    return Level1Result(
        clip_id="game1_Clip1", source="auto", status="ok" if usable else "auto_failed",
        image_size=(192, 128), H_img2court=H,
        H_court2img=np.linalg.inv(H) if usable else None).save(path)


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


@pytest.mark.parametrize("prior_settings", ["omitted", None, {}], ids=["omitted", "null", "empty"])
def test_no_prior_accepts_optional_court_configuration(tmp_path, prior_settings):
    directory = tmp_path / "frames"
    truth = _frames(directory)
    config = _tracker_config(tmp_path / "level2.yaml", prior_settings)
    original_config = config.read_bytes()
    artifact = track_frame_directory(directory, tmp_path / "tracker", clip_id="game1_Clip1",
                                     fps=30, domain="synthetic_render", config_path=config)
    track = BallTrack.load(artifact.track_path)
    observed, measured = track.raw_points()
    assert len(observed) / len(truth) > 0.8
    assert np.mean(np.linalg.norm(measured - truth[observed], axis=1)) < 2
    assert track.court_prior is False
    provenance = json.loads(artifact.provenance_path.read_text())
    assert provenance["court_prior"] is False
    assert provenance["effective_level2_config"]["court_prior"]["use"] is False
    assert config.read_bytes() == original_config


@pytest.mark.parametrize("prior_settings", ["omitted", None, {}, {"side_margin_m": 4.0}],
                         ids=["omitted", "null", "empty", "incomplete"])
def test_requested_prior_rejects_incomplete_configuration(tmp_path, prior_settings):
    directory = tmp_path / "frames"
    _frames(directory, n=1)
    config = _tracker_config(tmp_path / "level2.yaml", prior_settings)
    court = _court_result(tmp_path / "court.json")
    output = tmp_path / "tracker"
    with pytest.raises(ValueError, match="court prior configuration is missing"):
        track_frame_directory(directory, output, clip_id="game1_Clip1", fps=30,
                              domain="synthetic_render", config_path=config, court_path=court)
    assert not output.exists()


@pytest.mark.parametrize(("problem", "error", "message"),
                         [("missing", FileNotFoundError, "court.json"),
                          ("unusable", ValueError, "court prior is unusable")])
def test_requested_prior_never_silently_disables_invalid_results(tmp_path, problem, error, message):
    directory = tmp_path / "frames"
    _frames(directory, n=1)
    court = tmp_path / "court.json"
    if problem == "unusable":
        _court_result(court, usable=False)
    output = tmp_path / "tracker"
    with pytest.raises(error, match=message):
        track_frame_directory(directory, output, clip_id="game1_Clip1", fps=30,
                              domain="synthetic_render", court_path=court)
    assert not output.exists()


def test_valid_requested_prior_still_tracks_measured_ball_positions(tmp_path):
    directory = tmp_path / "frames"
    truth = _frames(directory)
    court = _court_result(tmp_path / "court.json")
    artifact = track_frame_directory(directory, tmp_path / "tracker", clip_id="game1_Clip1",
                                     fps=30, domain="synthetic_render", court_path=court)
    track = BallTrack.load(artifact.track_path)
    observed, measured = track.raw_points()
    assert len(observed) / len(truth) > 0.8
    assert np.mean(np.linalg.norm(measured - truth[observed], axis=1)) < 2
    assert track.court_prior is True
    provenance = json.loads(artifact.provenance_path.read_text())
    assert provenance["court_prior"] is True
    assert provenance["effective_level2_config"]["court_prior"]["use"] is True


def _assert_tracking_artifact(artifact, output, truth):
    assert artifact.track_path == output.resolve() / "clip.csv"
    assert artifact.provenance_path == output.resolve() / "provenance.json"
    track = BallTrack.load(artifact.track_path)
    observed, measured = track.raw_points()
    assert len(observed) / len(truth) > 0.8
    assert np.mean(np.linalg.norm(measured - truth[observed], axis=1)) < 2
    provenance_text = artifact.provenance_path.read_text()
    assert json.loads(provenance_text)["n_frames"] == len(truth)
    assert ".level3-" not in provenance_text


def test_concurrent_tracker_rejects_shared_output_during_real_inference(tmp_path, monkeypatch):
    directory = tmp_path / "frames"
    truth = _frames(directory, n=12)
    output = tmp_path / "tracker"
    entered, release = Event(), Event()
    detect = track_input.BallDetector.detect_clip

    def held_detect(self, frames, background=None):
        entered.set()
        assert release.wait(10), "inference release timed out"
        return detect(self, frames, background)

    monkeypatch.setattr(track_input.BallDetector, "detect_clip", held_detect)
    with ThreadPoolExecutor(max_workers=1) as executor:
        winner = executor.submit(track_frame_directory, directory, output,
                                 clip_id="clip", fps=30, domain="synthetic_render")
        try:
            assert entered.wait(10), "inference did not start"
            with pytest.raises(FileExistsError, match="output is already in use"):
                track_frame_directory(directory, output.parent / "." / output.name,
                                      clip_id="intruder", fps=30, domain="synthetic_render")
            assert not output.exists()
        finally:
            release.set()
        artifact = winner.result(timeout=10)
    _assert_tracking_artifact(artifact, output, truth)
    assert sorted(path.name for path in output.iterdir()) == ["clip.csv", "provenance.json"]


def test_concurrent_tracker_outputs_produce_independent_pixel_tracks(tmp_path, monkeypatch):
    directories = [tmp_path / "frames-a", tmp_path / "frames-b"]
    truths = [_frames(directories[0], n=12, y=40), _frames(directories[1], n=12, y=90)]
    outputs = [tmp_path / "tracker-a", tmp_path / "tracker-b"]
    inference = Barrier(2, timeout=10)
    detect = track_input.BallDetector.detect_clip

    def synchronized_detect(self, frames, background=None):
        inference.wait()
        return detect(self, frames, background)

    monkeypatch.setattr(track_input.BallDetector, "detect_clip", synchronized_detect)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(track_frame_directory, directory, output,
                                   clip_id="clip", fps=30, domain="synthetic_render")
                   for directory, output in zip(directories, outputs)]
        artifacts = [future.result(timeout=10) for future in futures]
    for artifact, output, truth in zip(artifacts, outputs, truths):
        _assert_tracking_artifact(artifact, output, truth)


@pytest.mark.parametrize("existing_empty", [False, True], ids=["fresh", "empty"])
@pytest.mark.parametrize("failure", ["input", "inference", "provenance"])
def test_tracker_failure_discards_private_work_and_allows_retry(tmp_path, monkeypatch, existing_empty, failure):
    directory = tmp_path / "frames"
    truth = _frames(directory, n=12)
    output = tmp_path / "tracker"
    if existing_empty:
        output.mkdir()
    original_entries = set(tmp_path.iterdir())
    damaged_frame = directory / "0001.png"
    original_frame = damaged_frame.read_bytes()
    with monkeypatch.context() as patch:
        if failure == "input":
            damaged_frame.write_bytes(b"not an image")
            error, message = OSError, "could not decode source frame"
        elif failure == "inference":
            detect = track_input.BallDetector.detect_clip

            def failed_detect(self, frames, background=None):
                detect(self, frames, background)
                raise RuntimeError("inference failed")

            patch.setattr(track_input.BallDetector, "detect_clip", failed_detect)
            error, message = RuntimeError, "inference failed"
        else:
            write_text = Path.write_text

            def failed_provenance(path, text, *args, **kwargs):
                if path.name == "provenance.json":
                    write_text(path, text[:20], *args, **kwargs)
                    raise OSError("provenance write failed")
                return write_text(path, text, *args, **kwargs)

            patch.setattr(Path, "write_text", failed_provenance)
            error, message = OSError, "provenance write failed"
        with pytest.raises(error, match=message):
            track_frame_directory(directory, output, clip_id="clip", fps=30, domain="synthetic_render")
    damaged_frame.write_bytes(original_frame)
    assert set(tmp_path.iterdir()) == original_entries
    assert output.exists() is existing_empty
    if existing_empty:
        assert list(output.iterdir()) == []
    artifact = track_frame_directory(directory, output, clip_id="clip", fps=30, domain="synthetic_render")
    _assert_tracking_artifact(artifact, output, truth)
