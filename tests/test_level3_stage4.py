from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread, current_thread

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from level2.config import load_config
from level2.io_schema import BallTrack, track_from_labels
import level3.stage4 as stage4
from level3.integration import PairCase, load_pair_manifest, save_pair_manifest
from level3.io_schema import BounceReference, BounceResult, ReferenceEvent
from level3.stage4 import main


def _paired_fixture(tmp_path, missing=False):
    directory = tmp_path / "inputs"
    directory.mkdir()
    origin, n = 2, 61
    local = np.arange(n + origin) - origin
    xy = np.column_stack((100 + 4 * local, 400 - 8 * np.abs(local - 27.35)))
    labels = pd.DataFrame({"frame": np.arange(len(xy)), "x": xy[:, 0], "y": xy[:, 1]})
    tracker = track_from_labels("game1_Clip1", labels, 30, source="tracker")
    if missing:
        indices = np.arange(18 + origin, 38 + origin)
        tracker.df.loc[indices, ["x_raw", "y_raw"]] = np.nan
        tracker.df.loc[indices, "state"] = "predicted"
    tracker_path = tracker.save(directory / "tracker.csv")
    oracle_labels = pd.DataFrame({"frame": np.arange(n), "x": xy[origin:, 0], "y": xy[origin:, 1]})
    oracle = track_from_labels("game1_Clip1", oracle_labels, 30, source="ground_truth")
    oracle_path = oracle.save(directory / "oracle.csv")
    reference = BounceReference("game1_Clip1", 30, n, [ReferenceEvent(27.35, 27.35 / 30)],
                                "game1", "dev", "ground_truth")
    reference_path = reference.save(directory / "reference.json")
    case = PairCase("game1_Clip1", tracker_path, oracle_path, reference_path, "game1", "dev",
                    "real_video", 0, origin, (640, 480))
    manifest = save_pair_manifest([case], directory / "pairs.json")
    return case, manifest


def test_four_condition_pipeline_aligns_original_frames_and_fitted_events(tmp_path):
    _, manifest = _paired_fixture(tmp_path)
    output = tmp_path / "evaluation"
    main(["evaluate", "--pairs", str(manifest), "--output", str(output)])
    report = json.loads((output / "comparison.json").read_text())
    for condition in ("reference_baseline", "reference_piecewise", "tracker_baseline", "tracker_piecewise"):
        assert report["four_conditions"]["methods"][condition]["tp"] == 1
    prediction = BounceResult.load(output / "predictions" / "tracker_piecewise" / "game1_Clip1.json")
    assert prediction.events[0].frame == pytest.approx(27.35, abs=0.1)
    alignment = json.loads((output / "alignment" / "game1_Clip1.json").read_text())
    assert (alignment["original_start_frame"], alignment["original_end_frame"]) == (2, 62)
    assert alignment["tracker_slice_start"] == 2
    diagnostics = json.loads((output / "diagnostics" / "game1_Clip1.json").read_text())
    assert diagnostics["tracking_quality"]["correct_position_recall"] == 1
    assert (output / "report.md").is_file()


def test_prediction_only_gaps_remain_real_false_negatives_in_four_way_report(tmp_path):
    _, manifest = _paired_fixture(tmp_path, missing=True)
    output = tmp_path / "evaluation"
    main(["evaluate", "--pairs", str(manifest), "--output", str(output)])
    report = json.loads((output / "comparison.json").read_text())
    summaries = report["four_conditions"]["methods"]
    assert summaries["reference_piecewise"]["tp"] == 1
    assert summaries["tracker_piecewise"]["fn"] == 1
    assert summaries["tracker_piecewise"]["n_unknown_clips"] == 1
    assert report["tracking_effect"]["piecewise"]["n_common_matched_events"] == 0
    diagnostics = json.loads((output / "diagnostics" / "game1_Clip1.json").read_text())
    flags = diagnostics["reference_events"][0]["diagnostic_flags"]
    assert "predicted_positions_present" in flags
    assert "tracker_degradation_signal:piecewise" in flags


def test_changed_event_answers_do_not_change_any_prediction(tmp_path):
    case, manifest = _paired_fixture(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    main(["evaluate", "--pairs", str(manifest), "--output", str(first)])
    reference = BounceReference.load(case.reference)
    reference.events = [ReferenceEvent(45, 1.5)]
    reference.save(case.reference)
    main(["evaluate", "--pairs", str(manifest), "--output", str(second)])
    for condition in ("reference_baseline", "reference_piecewise", "tracker_baseline", "tracker_piecewise"):
        a = BounceResult.load(first / "predictions" / condition / "game1_Clip1.json")
        b = BounceResult.load(second / "predictions" / condition / "game1_Clip1.json")
        assert a.events == b.events
    metrics = json.loads((second / "comparison.json").read_text())["four_conditions"]["methods"]
    assert metrics["tracker_piecewise"]["tp"] == 0 and metrics["tracker_piecewise"]["fn"] == 1


def test_unselected_unavailable_split_does_not_block_valid_evaluation(tmp_path):
    case, _ = _paired_fixture(tmp_path)
    other = replace(case, clip_id="game7_Clip2", group_id="game7", split="eval",
                    tracker=tmp_path / "unavailable.csv", oracle=tmp_path / "unavailable_oracle.csv",
                    reference=tmp_path / "unavailable_reference.json")
    manifest = save_pair_manifest([case, other], tmp_path / "both.json")
    with pytest.raises(ValueError, match="choose --split"):
        main(["evaluate", "--pairs", str(manifest), "--output", str(tmp_path / "pooled")])
    output = tmp_path / "dev"
    main(["evaluate", "--pairs", str(manifest), "--split", "dev", "--output", str(output)])
    report = json.loads((output / "comparison.json").read_text())
    assert report["four_conditions"]["n_clips"] == 1
    assert report["four_conditions"]["methods"]["tracker_piecewise"]["tp"] == 1


@pytest.mark.parametrize("omit_prior_settings", [False, True])
def test_capture_infers_from_pixels_not_wrong_oracle_positions_or_event_answers(tmp_path, omit_prior_settings):
    clip_id, n = "game1_Clip1", 18
    frames = tmp_path / "images" / "game1" / "Clip1"
    frames.mkdir(parents=True)
    truth = np.column_stack((20 + 8 * np.arange(n), np.full(n, 70)))
    for frame, point in enumerate(truth):
        image = np.zeros((128, 192, 3), np.uint8)
        cv2.circle(image, tuple(map(int, point)), 3, (60, 225, 210), -1)
        assert cv2.imwrite(str(frames / f"{frame:04d}.png"), image)
    source = tmp_path / "oracle"
    source.mkdir()
    wrong = truth + np.array([20, 0])
    labels = pd.DataFrame({"frame": np.arange(n), "x": wrong[:, 0], "y": wrong[:, 1]})
    oracle = track_from_labels(clip_id, labels, 30, source="ground_truth")
    oracle.save(source / "oracle.csv")
    # Capture must not read these answers; only evaluation opens references.
    (source / "reference.json").write_text("not a valid event reference")
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": "1.0", "cases": [
        {"clip_id": clip_id, "track": "oracle.csv", "reference": "reference.json",
         "group_id": "game1", "split": "dev"}]}))
    output = tmp_path / "capture"
    arguments = ["capture", "--oracle-manifest", str(manifest), "--frames-root", str(tmp_path / "images"),
                 "--domain", "synthetic_render", "--oracle-start-frame", "0", "--image-size", "192", "128",
                 "--output", str(output)]
    if omit_prior_settings:
        cfg = load_config()
        del cfg["court_prior"]
        config = tmp_path / "level2.yaml"
        config.write_text(yaml.safe_dump(cfg))
        arguments.extend(["--level2-config", str(config)])
    main(arguments)
    case, = load_pair_manifest(output / "pairs.json")
    tracker = BallTrack.load(case.tracker)
    observed, measured = tracker.raw_points()
    assert len(observed) / n > 0.8
    assert np.mean(np.linalg.norm(measured - truth[observed], axis=1)) < 2
    assert np.mean(np.linalg.norm(measured - wrong[observed], axis=1)) > 15
    assert case.domain == "synthetic_render" and tracker.source == "tracker"


def test_reference_source_does_not_falsely_certify_media_domain(tmp_path):
    case, _ = _paired_fixture(tmp_path)
    case = replace(case, domain="synthetic_render")
    manifest = save_pair_manifest([case], tmp_path / "rendered.json")
    output = tmp_path / "evaluation"
    main(["evaluate", "--pairs", str(manifest), "--output", str(output)])
    experiment = json.loads((output / "experiment.json").read_text())
    assert experiment["cases"][0]["domain"] == "synthetic_render"
    report = json.loads((output / "comparison.json").read_text())
    assert report["four_conditions"]["methods"]["tracker_piecewise"]["tp"] == 1


def _capture_fixture(tmp_path):
    n = 18
    truth = np.column_stack((20 + 8 * np.arange(n), np.full(n, 70)))
    source = tmp_path / "oracle"
    source.mkdir()
    cases = []
    for clip in ("Clip1", "Clip2"):
        clip_id = f"game1_{clip}"
        frames = tmp_path / "images" / "game1" / clip
        frames.mkdir(parents=True)
        for frame, point in enumerate(truth):
            image = np.zeros((128, 192, 3), np.uint8)
            cv2.circle(image, tuple(map(int, point)), 3, (60, 225, 210), -1)
            assert cv2.imwrite(str(frames / f"{frame:04d}.png"), image)
        labels = pd.DataFrame({"frame": np.arange(n), "x": truth[:, 0], "y": truth[:, 1]})
        track_from_labels(clip_id, labels, 30, source="ground_truth").save(source / f"{clip_id}.csv")
        BounceReference(clip_id, 30, n, [], "game1", "dev", "ground_truth").save(
            source / f"{clip_id}.json")
        cases.append({"clip_id": clip_id, "track": f"{clip_id}.csv", "reference": f"{clip_id}.json",
                      "group_id": "game1", "split": "dev"})
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": "1.0", "cases": cases}))
    return ["capture", "--oracle-manifest", str(manifest), "--frames-root", str(tmp_path / "images"),
            "--domain", "synthetic_render", "--oracle-start-frame", "0", "--image-size", "192", "128"]


@contextmanager
def _paused_job(monkeypatch, symbol, arguments):
    entered, release = Event(), Event()
    original = getattr(stage4, symbol)
    outcome = []

    def paused(*args, **kwargs):
        result = original(*args, **kwargs)
        if current_thread() is worker and not entered.is_set():
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("stage4 worker was not released")
        return result

    def run():
        try:
            outcome.append(main(arguments))
        except BaseException as exc:
            outcome.append(exc)

    monkeypatch.setattr(stage4, symbol, paused)
    worker = Thread(target=run, daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=10), outcome
        yield
    finally:
        release.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
    assert outcome == [0]


def _snapshot(output):
    return {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}


def _assert_captured(output, clip_ids):
    cases = load_pair_manifest(output / "pairs.json")
    assert {case.clip_id for case in cases} == set(clip_ids)
    rows = json.loads((output / "pairs.json").read_text())["cases"]
    for case, row in zip(cases, rows):
        expected = output.resolve() / "tracker" / case.clip_id
        assert case.tracker == expected / f"{case.clip_id}.csv"
        assert case.provenance == expected / "provenance.json"
        assert BallTrack.load(case.tracker).clip_id == case.clip_id
        assert case.provenance.is_file()
        assert case.oracle.is_file() and case.reference.is_file() and case.frames_dir.is_dir()
        assert row["tracker"] == f"tracker/{case.clip_id}/{case.clip_id}.csv"
        assert row["provenance"] == f"tracker/{case.clip_id}/provenance.json"


@pytest.mark.parametrize("competing_clip", ["game1_Clip1", "game1_Clip2"])
def test_capture_reserves_whole_root_but_allows_independent_outputs(tmp_path, monkeypatch, competing_clip):
    arguments = _capture_fixture(tmp_path)
    output, separate = tmp_path / "capture", tmp_path / "separate"
    owner = [*arguments, "--clip-id", "game1_Clip1", "--output", str(output)]
    contender = [*arguments, "--clip-id", competing_clip, "--output", str(output)]
    with _paused_job(monkeypatch, "track_frame_directory", owner):
        assert not output.exists()
        with pytest.raises(FileExistsError, match="output is already in use"):
            main(contender)
        main([*arguments, "--clip-id", competing_clip, "--output", str(separate)])
        _assert_captured(separate, [competing_clip])
        assert not output.exists()
    _assert_captured(output, ["game1_Clip1"])
    preserved = _snapshot(output)
    with pytest.raises(FileExistsError, match="nonempty"):
        main(contender)
    assert _snapshot(output) == preserved


def test_evaluate_reserves_whole_root_but_allows_independent_outputs(tmp_path, monkeypatch):
    _, manifest = _paired_fixture(tmp_path)
    output, separate = tmp_path / "evaluation", tmp_path / "separate"
    arguments = ["evaluate", "--pairs", str(manifest)]
    with _paused_job(monkeypatch, "_json", [*arguments, "--output", str(output)]):
        assert not output.exists()
        with pytest.raises(FileExistsError, match="output is already in use"):
            main([*arguments, "--output", str(output)])
        main([*arguments, "--output", str(separate)])
        independent = json.loads((separate / "comparison.json").read_text())
        assert independent["four_conditions"]["methods"]["tracker_piecewise"]["tp"] == 1
        assert not output.exists()
    report = json.loads((output / "comparison.json").read_text())
    assert report["four_conditions"]["methods"]["tracker_piecewise"]["tp"] == 1
    preserved = _snapshot(output)
    with pytest.raises(FileExistsError, match="nonempty"):
        main([*arguments, "--output", str(output)])
    assert _snapshot(output) == preserved


@pytest.mark.parametrize("command", ["capture", "evaluate"])
@pytest.mark.parametrize("existing_empty", [False, True])
def test_failed_stage4_outputs_are_unpublished_cleaned_and_retryable(
        tmp_path, monkeypatch, command, existing_empty):
    if command == "capture":
        arguments = _capture_fixture(tmp_path)
        symbol = "save_pair_manifest"
    else:
        _, manifest = _paired_fixture(tmp_path)
        arguments = ["evaluate", "--pairs", str(manifest)]
        symbol = "_json"
    output = tmp_path / "output"
    if existing_empty:
        output.mkdir()
    arguments.extend(["--output", str(output)])
    before = set(tmp_path.iterdir())
    written = []
    original = getattr(stage4, symbol)

    def fail_after_write(*args, **kwargs):
        result = original(*args, **kwargs)
        path = args[1] if command == "capture" else args[0]
        assert path.is_file()
        written.append(path)
        raise RuntimeError("failure after real artifact writes")

    with monkeypatch.context() as patch:
        patch.setattr(stage4, symbol, fail_after_write)
        with pytest.raises(RuntimeError, match="failure after real artifact writes"):
            main(arguments)
    assert written and all(not path.exists() for path in written)
    assert set(tmp_path.iterdir()) == before
    assert output.exists() is existing_empty
    if existing_empty:
        assert not any(output.iterdir())
    main(arguments)
    if command == "capture":
        _assert_captured(output, ["game1_Clip1", "game1_Clip2"])
    else:
        assert (output / "report.md").is_file()
        report = json.loads((output / "comparison.json").read_text())
        assert report["four_conditions"]["methods"]["tracker_piecewise"]["tp"] == 1
    preserved = _snapshot(output)
    with pytest.raises(FileExistsError, match="nonempty"):
        main(arguments)
    assert _snapshot(output) == preserved


def test_published_capture_pairs_and_evaluation_overlay_paths_are_final(tmp_path, capsys):
    capture, evaluation = tmp_path / "capture", tmp_path / "evaluation"
    arguments = _capture_fixture(tmp_path)
    main([*arguments, "--clip-id", "game1_Clip1", "--output", str(capture)])
    _assert_captured(capture, ["game1_Clip1"])
    main(["evaluate", "--pairs", str(capture / "pairs.json"), "--overlay", "--output", str(evaluation)])
    experiment = json.loads((evaluation / "experiment.json").read_text())
    case, = experiment["cases"]
    assert case["domain"] == "synthetic_render"
    video = Path(case["overlay"])
    assert video == evaluation.resolve() / "videos" / "game1_Clip1.mp4"
    assert video.is_file() and video.stat().st_size > 0
    assert Path(case["producer"]["path"]) == capture.resolve() / "tracker" / "game1_Clip1" / "provenance.json"
    assert Path(case["producer"]["path"]).is_file()
    printed = capsys.readouterr().out
    assert f"Paired manifest: {(capture / 'pairs.json').resolve()}" in printed
    assert f"Report: {(evaluation / 'report.md').resolve()}" in printed
