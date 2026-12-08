from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pandas as pd
import pytest

import level3.run as run_module
from level2.io_schema import track_from_labels
from level3.io_schema import BounceReference, BounceResult, ReferenceEvent
from level3.run import main


def _write_track(tmp_path):
    times = np.arange(61) / 30
    labels = pd.DataFrame({"frame": np.arange(61), "x": 100 + 120 * times,
                           "y": 400 - 240 * np.abs(times - 27.35 / 30)})
    return track_from_labels("clip", labels, 30, source="tracker").save(tmp_path / "input.csv")


@pytest.mark.parametrize("method", ["baseline", "piecewise"])
def test_reference_answers_change_metrics_not_predictions(tmp_path, method):
    track = _write_track(tmp_path)
    results, summaries = [], []
    for index, truth_frame in enumerate((27.35, 45.0)):
        reference = BounceReference("clip", 30, 61, [ReferenceEvent(truth_frame, truth_frame / 30)],
                                    "game1", "dev", "ground_truth")
        ref_path = reference.save(tmp_path / f"truth_{index}.json")
        output = tmp_path / f"run_{index}"
        assert main(["--track", str(track), "--reference", str(ref_path),
                     "--method", method, "--output", str(output)]) == 0
        results.append(BounceResult.load(output / "clip.json"))
        summaries.append(json.loads((output / "summary.json").read_text()))
    assert results[0].events == results[1].events
    assert results[0].status == results[1].status == "bounce_detected"
    assert summaries[0]["tp"] == 1 and summaries[0]["fn"] == 0
    assert summaries[1]["tp"] == 0 and summaries[1]["fn"] == 1 and summaries[1]["fp"] == 1


@pytest.mark.parametrize("method", ["baseline", "piecewise"])
def test_selected_split_predicts_without_opening_unselected_holdout(tmp_path, method):
    track = _write_track(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": "1.0", "cases": [
        {"clip_id": "clip", "track": track.name, "reference": None, "group_id": "game1", "split": "dev"},
        {"clip_id": "holdout", "track": "not_downloaded.csv", "reference": None,
         "group_id": "game8", "split": "eval"},
    ]}))
    output = tmp_path / "run"
    main(["--manifest", str(manifest), "--split", "dev", "--method", method, "--output", str(output)])
    result = BounceResult.load(output / "clip.json")
    assert result.status == "bounce_detected"
    assert abs(result.events[0].frame - 27.35) <= 1
    assert result.source == "tracker"


def test_manifest_reference_group_mismatch_is_not_scored(tmp_path):
    track = _write_track(tmp_path)
    reference = BounceReference("clip", 30, 61, [ReferenceEvent(27, 0.9)], "game8", "eval", "ground_truth")
    ref_path = reference.save(tmp_path / "wrong_group.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": "1.0", "cases": [
        {"clip_id": "clip", "track": track.name, "reference": ref_path.name,
         "group_id": "game1", "split": "dev"},
    ]}))
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="group/split"):
        main(["--manifest", str(manifest), "--evaluate", "--output", str(output)])
    assert not (output / "summary.json").exists()


def test_run_refuses_to_replace_existing_results(tmp_path):
    track = _write_track(tmp_path)
    output = tmp_path / "run"
    main(["--track", str(track), "--output", str(output)])
    original = (output / "clip.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        main(["--track", str(track), "--output", str(output)])
    assert error.value.code == 2
    assert (output / "clip.json").read_bytes() == original


def test_both_methods_compare_identical_reference_events(tmp_path):
    track = _write_track(tmp_path)
    truth_frame = 27.35
    reference = BounceReference("clip", 30, 61, [ReferenceEvent(truth_frame, truth_frame / 30)],
                                "game1", "dev", "ground_truth")
    ref_path = reference.save(tmp_path / "truth.json")
    output = tmp_path / "comparison"
    main(["--track", str(track), "--reference", str(ref_path), "--method", "both",
          "--output", str(output)])
    baseline = BounceResult.load(output / "baseline" / "clip.json")
    piecewise = BounceResult.load(output / "piecewise" / "clip.json")
    baseline_error = abs(baseline.events[0].frame - truth_frame)
    piecewise_error = abs(piecewise.events[0].frame - truth_frame)
    assert piecewise_error < baseline_error
    comparison = json.loads((output / "comparison.json").read_text())
    assert comparison["n_common_matched_events"] == 1
    assert comparison["methods"]["baseline"]["tp"] == comparison["methods"]["piecewise"]["tp"] == 1
    assert comparison["common_matched_timing"]["piecewise"]["mean_error_frames"] == pytest.approx(piecewise_error)
    assert piecewise.fit_diagnostics


def test_concurrent_prediction_rejects_same_destination_without_corrupting_winner(tmp_path, monkeypatch):
    track = _write_track(tmp_path)
    output = tmp_path / "run"
    entered, release = Event(), Event()
    original = run_module.detect_bounces

    def pause_prediction(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("prediction was not released")
        return original(*args, **kwargs)

    monkeypatch.setattr(run_module, "detect_bounces", pause_prediction)
    arguments = ["--track", str(track), "--output", str(output)]
    with ThreadPoolExecutor(max_workers=1) as workers:
        first = workers.submit(main, arguments)
        try:
            assert entered.wait(5)
            with pytest.raises(FileExistsError, match="in use"):
                main(arguments)
            assert not output.exists()
        finally:
            release.set()
        assert first.result(timeout=10) == 0
    result = BounceResult.load(output / "clip.json")
    assert result.status == "bounce_detected"
    assert result.events[0].frame == pytest.approx(27.35, abs=1)


def test_different_prediction_destinations_run_concurrently_with_independent_metrics(tmp_path, monkeypatch):
    track = _write_track(tmp_path)
    rendezvous = Barrier(2)
    original = run_module.detect_bounces

    def synchronized_prediction(*args, **kwargs):
        rendezvous.wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_module, "detect_bounces", synchronized_prediction)
    jobs = []
    for index, frame in enumerate((27.35, 45.0)):
        reference = BounceReference("clip", 30, 61, [ReferenceEvent(frame, frame / 30)],
                                    "game1", "dev", "ground_truth")
        path = reference.save(tmp_path / f"reference_{index}.json")
        output = tmp_path / f"run_{index}"
        jobs.append((output, ["--track", str(track), "--reference", str(path), "--output", str(output)]))
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(main, arguments) for _, arguments in jobs]
        assert [future.result(timeout=10) for future in futures] == [0, 0]
    summaries = [json.loads((output / "summary.json").read_text()) for output, _ in jobs]
    assert summaries[0]["tp"] == 1 and summaries[0]["fn"] == 0
    assert summaries[1]["tp"] == 0 and summaries[1]["fn"] == 1 and summaries[1]["fp"] == 1
    for output, _ in jobs:
        assert BounceResult.load(output / "clip.json").events[0].frame == pytest.approx(27.35, abs=1)


@pytest.mark.parametrize("existing_empty", [False, True])
def test_failed_prediction_publishes_no_partial_results_and_can_retry(tmp_path, monkeypatch, existing_empty):
    track = _write_track(tmp_path)
    reference = BounceReference("clip", 30, 61, [ReferenceEvent(27.35, 27.35 / 30)],
                                "game1", "dev", "ground_truth")
    reference_path = reference.save(tmp_path / "reference.json")
    output = tmp_path / "run"
    if existing_empty:
        output.mkdir()
    arguments = ["--track", str(track), "--reference", str(reference_path), "--output", str(output)]

    def fail_metrics(*args, **kwargs):
        raise OSError("metrics write failed")

    with monkeypatch.context() as patch:
        patch.setattr(run_module, "_save_metrics", fail_metrics)
        with pytest.raises(OSError, match="metrics write failed"):
            main(arguments)
    assert output.is_dir() == existing_empty
    if existing_empty:
        assert not list(output.iterdir())
    assert main(arguments) == 0
    assert BounceResult.load(output / "clip.json").status == "bounce_detected"
    assert json.loads((output / "summary.json").read_text())["tp"] == 1
