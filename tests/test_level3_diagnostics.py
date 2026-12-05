import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from level2.io_schema import BallTrack, STATE_DETECTED, STATE_NONE, STATE_PREDICTED
from level3.diagnostics import diagnose_pair
from level3.integration import AlignedPair, PairCase
from level3.io_schema import BounceEvent, BounceReference, BounceResult, ReferenceEvent


KEYS = ("reference_baseline", "reference_piecewise", "tracker_baseline", "tracker_piecewise")


def _track(source, states, *, offsets=None, ids=None):
    track = BallTrack.empty("clip", len(states), 30.0, source=source)
    track.df["t_sec"] += 2.0
    for frame, state in enumerate(states):
        track.df.loc[frame, "state"] = state
        if state == STATE_NONE:
            continue
        track.df.loc[frame, ["x", "y"]] = [100 + frame, 200]
        track.df.loc[frame, "track_id"] = ids[frame] if ids is not None else 1
        if state == STATE_DETECTED:
            offset = offsets[frame] if offsets is not None else 0
            track.df.loc[frame, ["x_raw", "y_raw"]] = [100 + frame + offset, 200]
    track.validate()
    return track


def _inputs(n=12, *, tracker_states=None, oracle_states=None, offsets=None, ids=None, events=(5.0,)):
    tracker = _track("tracker", tracker_states or [STATE_DETECTED] * n, offsets=offsets, ids=ids)
    oracle = _track("ground_truth", oracle_states or [STATE_DETECTED] * n)
    case = PairCase(
        clip_id="clip", tracker=Path("tracker.csv"), oracle=Path("oracle.csv"), reference=Path("reference.json"),
        group_id="rally", split="eval", domain="real_video", tracker_start_frame=100,
        oracle_start_frame=100, image_size=(1280, 720),
    )
    pair = AlignedPair(case, tracker, oracle, {
        "original_start_frame": 100, "original_end_frame": 100 + n - 1, "n_frames": n,
        "tracker_slice_start": 0, "tracker_time_origin_sec": 2.0, "oracle_time_origin_sec": 2.0,
        "max_timestamp_difference_sec": 0.0, "timestamp_tolerance_sec": 0.002,
    })
    reference = BounceReference(
        "clip", 30.0, n, [ReferenceEvent(frame, 2 + frame / 30) for frame in events],
        "rally", "eval", "ground_truth",
    )
    return pair, reference


def _results(pair, *, frames=None, unknown=(), ranges=None):
    frames = frames or {}
    results = {}
    for key in KEYS:
        source, method = key.split("_", 1)
        selected = frames.get(key, [5.0])
        if key in unknown:
            selected = []
        events = [BounceEvent(frame, 2 + frame / 30, (100, 200), 120, 90) for frame in selected]
        results[key] = BounceResult(
            "clip", 30.0, len(pair.tracker.df), "tracker" if source == "tracker" else pair.oracle.source,
            "bounce_detected" if events else "unknown" if key in unknown else "no_bounce",
            events=events, reason="low_detection_coverage" if key in unknown else None,
            n_detected=int((pair.tracker.df["state"] == STATE_DETECTED).sum()) if source == "tracker" else
            int((pair.oracle.df["state"] == STATE_DETECTED).sum()),
            evaluated_frame_range=(ranges or {}).get(key),
            method="velocity_change_baseline" if method == "baseline" else "piecewise_quadratic",
            config_hash="frozen-parameters",
        )
    return results


def test_raw_coverage_recall_and_conditional_errors_do_not_score_predictions_or_filtered_centers():
    pair, reference = _inputs(
        n=6,
        tracker_states=[STATE_DETECTED, STATE_PREDICTED, STATE_NONE, STATE_DETECTED, STATE_DETECTED, STATE_DETECTED],
        oracle_states=[STATE_DETECTED, STATE_DETECTED, STATE_DETECTED, STATE_DETECTED, STATE_NONE, STATE_DETECTED],
        offsets=[0, 0, 0, 10, 500, 0],
    )
    report = diagnose_pair(pair, reference, _results(pair))
    quality = report["tracking_quality"]
    assert quality["reference_known_frames"] == 5
    assert quality["raw_detected_frames"] == 4
    assert quality["raw_coverage"] == pytest.approx(4 / 6)
    assert quality["raw_coverage_on_reference_known_frames"] == pytest.approx(3 / 5)
    assert quality["predicted_fraction"] == pytest.approx(1 / 6)
    assert quality["missing_observations"] == 2
    assert quality["missing_reference_known_observations"] == 2
    assert quality["paired_raw_observations"] == 3
    assert quality["correct_position_recall"] == pytest.approx(2 / 5)
    assert quality["mean_measured_center_error_px"] == pytest.approx(10 / 3)
    assert quality["median_measured_center_error_px"] == 0
    assert quality["max_measured_center_error_px"] == 10
    assert quality["measured_positions_above_tolerance"] == 1
    assert quality["unscored_raw_detections"] == 1
    assert quality["largest_missing_run"] == 2
    assert quality["largest_absent_run"] == 1
    json.dumps(report, allow_nan=False)


def test_unknown_oracle_coordinates_leave_detections_unscored_not_positionally_false():
    pair, reference = _inputs(oracle_states=[STATE_NONE] * 12)
    results = _results(pair, unknown=("reference_baseline", "reference_piecewise"))
    report = diagnose_pair(pair, reference, results)
    quality = report["tracking_quality"]
    assert quality["reference_known_frames"] == 0
    assert quality["unscored_raw_detections"] == 12
    assert quality["measured_positions_above_tolerance"] == 0
    assert quality["correct_position_recall"] is None
    assert quality["mean_measured_center_error_px"] is None
    assert quality["raw_coverage"] == 1
    row = report["reference_events"][0]
    assert "oracle_positions_unavailable" in row["diagnostic_flags"]
    assert not any(flag.startswith("tracker_degradation_signal:") for flag in row["diagnostic_flags"])
    assert report["evaluation"]["reference_baseline"]["fn"] == 1
    assert json.loads(json.dumps(report, allow_nan=False))["tracking_quality"]["median_measured_center_error_px"] is None


def test_local_dropout_id_switches_and_model_failures_are_distinguished():
    states = [STATE_DETECTED] * 12
    states[3:6] = [STATE_PREDICTED, STATE_NONE, STATE_NONE]
    pair, reference = _inputs(tracker_states=states, ids=[1] * 6 + [2] * 6)
    results = _results(
        pair, frames={"reference_piecewise": [], "tracker_piecewise": []}, unknown=("tracker_baseline",),
    )
    report = diagnose_pair(pair, reference, results, window_frames=4)
    row = report["reference_events"][0]
    local = row["observation_window"]
    assert (local["start_frame"], local["end_frame"]) == (1, 9)
    assert (local["original_start_frame"], local["original_end_frame"]) == (101, 109)
    assert local["raw_support_before"] == 2
    assert local["raw_support_after"] == 4
    assert local["reference_raw_support_before"] == 4
    assert local["reference_raw_support_after"] == 4
    assert local["missing_observations"] == 3
    assert local["predicted_frames"] == 1
    assert local["largest_missing_run"] == 3
    assert local["track_switches"] == 1
    flags = row["diagnostic_flags"]
    assert "track_id_change" in flags
    assert "missing_raw_observations" in flags
    assert "tracker_degradation_signal:baseline" in flags
    assert "reference_input_failure:piecewise" in flags
    assert "tracker_degradation_signal:piecewise" not in flags
    assert row["outcomes"]["tracker_baseline"]["status"] == "unknown"
    assert row["outcomes"]["tracker_piecewise"]["status"] == "missed"
    assert report["evaluation"]["tracker_baseline"]["unknown"]
    assert report["evaluation"]["tracker_baseline"]["fn"] == 1


def test_unmatched_candidate_associations_separate_shared_model_ambiguity_from_tracker_only():
    pair, reference = _inputs(n=24, events=(5.0,))
    frames = {
        "reference_baseline": [5.0, 14.0], "tracker_baseline": [5.0, 15.0, 22.0],
        "reference_piecewise": [5.0, 18.0], "tracker_piecewise": [5.0, 18.5],
    }
    report = diagnose_pair(pair, reference, _results(pair, frames=frames))
    oracle_fp = report["false_positive_events"]["reference_baseline"][0]
    assert oracle_fp["frame"] == 14
    assert oracle_fp["original_frame"] == 114
    assert oracle_fp["nearby_reference_input_candidate"] is None
    assert oracle_fp["association"] == "reference_input_unmatched_candidate"
    shared, tracker_only = report["false_positive_events"]["tracker_baseline"]
    assert shared["association"] == "also_present_with_reference_input"
    assert shared["nearby_reference_input_candidate"] is True
    assert shared["reference_input_candidates"][0]["frame"] == 14
    assert shared["reference_input_candidates"][0]["matched_to_reference"] is False
    assert tracker_only["association"] == "tracker_input_only_candidate"
    assert tracker_only["nearby_reference_input_candidate"] is False
    assert tracker_only["reference_input_candidates"] == []
    assert report["evaluation"]["tracker_baseline"]["fp"] == 2
    assert report["false_positive_events"]["tracker_piecewise"][0]["reference_input_candidates"][0]["frame"] == 18


def test_all_four_outcomes_use_one_to_one_assignment_and_original_fractional_frames():
    pair, reference = _inputs(n=16, events=(4.0, 6.0))
    frames = {
        "reference_baseline": [5.0, 7.0],
        "reference_piecewise": [3.0, 4.25, 6.25, 10.0],
        "tracker_baseline": [5.0],
        "tracker_piecewise": [],
    }
    report = diagnose_pair(pair, reference, _results(pair, frames=frames), event_tolerance_frames=1.0)
    first, second = report["reference_events"]
    assert first["outcomes"]["reference_baseline"]["frame"] == 5
    assert second["outcomes"]["reference_baseline"]["frame"] == 7
    assert first["outcomes"]["reference_piecewise"]["original_frame"] == 104.25
    assert second["outcomes"]["reference_piecewise"]["original_frame"] == 106.25
    assert first["outcomes"]["reference_piecewise"]["absolute_time_error_sec"] == pytest.approx(0.25 / 30)
    tracker_statuses = [row["outcomes"]["tracker_baseline"]["status"] for row in (first, second)]
    assert sorted(tracker_statuses) == ["matched", "missed"]
    assert all(row["outcomes"]["tracker_piecewise"]["status"] == "missed" for row in (first, second))
    assert [row["frame"] for row in report["false_positive_events"]["reference_piecewise"]] == [3, 10]
    assert report["evaluation"]["tracker_baseline"]["fn"] == 1
    assert first["original_frame"] == 104


def test_outside_method_evaluated_range_is_unknown_but_still_a_false_negative():
    pair, reference = _inputs(events=(2.0, 8.0))
    results = _results(pair, frames={key: [8.0] for key in KEYS}, ranges={"tracker_baseline": (4, 10)})
    report = diagnose_pair(pair, reference, results, event_tolerance_frames=0)
    first = report["reference_events"][0]
    assert first["outcomes"]["tracker_baseline"]["status"] == "unknown"
    assert first["outcomes"]["tracker_baseline"]["reason"] == "outside_evaluated_frame_range"
    assert first["outcomes"]["reference_baseline"]["status"] == "missed"
    assert report["evaluation"]["tracker_baseline"]["fn"] == 1


def test_fractional_windows_keep_support_on_correct_sides_without_rounding_event():
    pair, reference = _inputs(events=(5.5,))
    report = diagnose_pair(pair, reference, _results(pair), window_frames=2)
    row = report["reference_events"][0]
    assert row["frame"] == 5.5
    assert row["original_frame"] == 105.5
    assert row["observation_window"]["start_frame"] == 4
    assert row["observation_window"]["end_frame"] == 7
    assert row["observation_window"]["raw_support_before"] == 2
    assert row["observation_window"]["raw_support_after"] == 2
    empty = diagnose_pair(pair, reference, _results(pair), window_frames=0)["reference_events"][0]["observation_window"]
    assert empty["n_frames"] == 0
    assert empty["raw_coverage"] is None
    assert empty["start_frame"] is None


def test_unknown_ids_do_not_manufacture_track_switches():
    pair, reference = _inputs(ids=[1, 1, -1, 2, 2, 2, 2, 2, 2, 2, 2, 2])
    quality = diagnose_pair(pair, reference, _results(pair))["tracking_quality"]
    assert quality["track_switches"] == 0
    assert quality["unknown_track_id_observations"] == 1


def test_negative_clip_keeps_unknown_and_unmatched_candidates():
    pair, reference = _inputs(events=())
    results = _results(pair, unknown=("tracker_piecewise",))
    report = diagnose_pair(pair, reference, results)
    assert report["reference_events"] == []
    assert report["false_positive_events"]["tracker_baseline"][0]["frame"] == 5
    assert report["evaluation"]["tracker_piecewise"]["unknown"]
    assert report["evaluation"]["tracker_piecewise"]["fn"] == 0
    assert report["evaluation"]["tracker_piecewise"]["correct_negative_clip"] is False
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("key", KEYS)
def test_result_source_mismatches_are_rejected(key):
    pair, reference = _inputs()
    results = _results(pair)
    results[key].source = "ground_truth" if key.startswith("tracker") else "tracker"
    with pytest.raises(ValueError, match="source"):
        diagnose_pair(pair, reference, results)


def test_only_the_four_frozen_experiments_and_equal_parameters_are_accepted():
    pair, reference = _inputs()
    results = _results(pair)
    with pytest.raises(ValueError, match="exactly"):
        diagnose_pair(pair, reference, {**results, "extra": results["tracker_baseline"]})
    with pytest.raises(ValueError, match="exactly"):
        diagnose_pair(pair, reference, {key: value for key, value in results.items() if key != "tracker_piecewise"})
    results["tracker_piecewise"].config_hash = "different"
    with pytest.raises(ValueError, match="same configuration"):
        diagnose_pair(pair, reference, results)


def test_identity_domain_and_alignment_mismatches_are_rejected():
    pair, reference = _inputs()
    results = _results(pair)
    with pytest.raises(ValueError, match="identity/group/split"):
        diagnose_pair(pair, replace(reference, group_id="other-rally"), results)
    with pytest.raises(ValueError, match="source.*domain"):
        diagnose_pair(AlignedPair(pair.case, pair.tracker, replace(pair.oracle, source="synthetic"), pair.alignment),
                      replace(reference, source="synthetic"), results)
    with pytest.raises(ValueError, match="alignment range"):
        diagnose_pair(AlignedPair(pair.case, pair.tracker, pair.oracle, {**pair.alignment, "original_end_frame": 999}),
                      reference, results)


@pytest.mark.parametrize("kwargs", [
    {"window_frames": -1}, {"window_frames": 1.5}, {"window_frames": True},
    {"position_tolerance_px": -1}, {"position_tolerance_px": float("nan")},
    {"event_tolerance_frames": float("inf")}, {"event_tolerance_frames": -1},
])
def test_invalid_diagnostic_windows_and_tolerances_are_rejected(kwargs):
    pair, reference = _inputs()
    with pytest.raises(ValueError):
        diagnose_pair(pair, reference, _results(pair), **kwargs)


def test_nonfinite_raw_positions_are_rejected_instead_of_emitting_nonfinite_json():
    pair, reference = _inputs()
    pair.tracker.df.loc[0, "x_raw"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        diagnose_pair(pair, reference, _results(pair))


def test_large_finite_errors_have_finite_mean_and_median_summaries():
    pair, reference = _inputs(offsets=[1e308] * 12)
    report = diagnose_pair(pair, reference, _results(pair))
    quality = report["tracking_quality"]
    assert quality["mean_measured_center_error_px"] == pytest.approx(1e308)
    assert quality["median_measured_center_error_px"] == pytest.approx(1e308)
    json.dumps(report, allow_nan=False)
