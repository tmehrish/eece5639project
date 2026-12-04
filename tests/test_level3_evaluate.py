import json
import math
from dataclasses import replace

import pytest

from level3.evaluate import compare_methods, evaluate_result, match_events, summarize
from level3.io_schema import BounceEvent, BounceReference, BounceResult, ReferenceEvent


def _predicted(frames, times=None):
    return [
        BounceEvent(
            frame=float(frame),
            t_sec=float(times[index] if times is not None else frame / 30),
            image_xy=(100.0, 200.0),
            velocity_change_px_s=120.0,
            turn_deg=90.0,
        )
        for index, frame in enumerate(frames)
    ]


def _reference(frames, times=None):
    return BounceReference(
        clip_id="clip",
        fps=30.0,
        n_frames=100,
        events=[
            ReferenceEvent(
                frame=float(frame),
                t_sec=float(times[index] if times is not None else frame / 30),
            )
            for index, frame in enumerate(frames)
        ],
        group_id="scene1",
        split="dev",
        source="synthetic",
    )


def _result(frames, times=None, status=None):
    return BounceResult(
        clip_id="clip",
        fps=30.0,
        n_frames=100,
        source="synthetic",
        status=status or ("bounce_detected" if frames else "no_bounce"),
        events=_predicted(frames, times),
        n_detected=100,
        reason="insufficient support" if status == "unknown" else None,
    )


def test_tolerance_is_inclusive_but_not_rounded_up():
    reference = _reference([10]).events
    assert match_events(_predicted([12]), reference, 2.0) == [(0, 0)]
    assert match_events(_predicted([math.nextafter(12.0, math.inf)]), reference, 2.0) == []


def test_zero_tolerance_only_matches_exact_fractional_frames():
    reference = _reference([10.25]).events
    assert match_events(_predicted([10.25]), reference, 0.0) == [(0, 0)]
    assert match_events(_predicted([10.250001]), reference, 0.0) == []


@pytest.mark.parametrize("tolerance", [-1.0, math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("empty", [False, True])
def test_invalid_tolerance_is_rejected_even_without_events(tolerance, empty):
    predicted = [] if empty else _predicted([10])
    reference = [] if empty else _reference([10]).events
    with pytest.raises(ValueError, match="tolerance_frames"):
        match_events(predicted, reference, tolerance)


@pytest.mark.parametrize(
    ("predicted", "reference", "expected"),
    [
        ([11, 9], [10, 12], [(0, 1), (1, 0)]),
        # The zero-error edge (11, 11) must not prevent two valid matches.
        ([11, 12], [10, 11], [(0, 0), (1, 1)]),
    ],
)
def test_matching_maximizes_cardinality_before_error(predicted, reference, expected):
    assert match_events(_predicted(predicted), _reference(reference).events, 1.0) == expected


def test_matching_minimizes_total_error_and_preserves_original_indices():
    assert match_events(_predicted([8, 10]), _reference([11, 9]).events, 3.0) == [
        (0, 1),
        (1, 0),
    ]


def test_competing_predictions_choose_closest_one_to_one_assignment():
    assert match_events(
        _predicted([8.5, 10.25, 12.5]), _reference([10, 12]).events, 2.0
    ) == [(1, 0), (2, 1)]
    row = evaluate_result(_result([8.5, 10.25, 12.5]), _reference([10, 12]))
    assert (row["tp"], row["fp"], row["fn"]) == (2, 1, 0)
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["recall"] == 1.0
    assert row["f1"] == pytest.approx(0.8)


def test_duplicate_predictions_cannot_reuse_reference_event():
    matches = match_events(_predicted([10, 10]), _reference([10]).events, 0)
    assert len(matches) == 1
    assert matches[0][1] == 0
    row = evaluate_result(_result([10, 10]), _reference([10]), 0)
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 0)


@pytest.mark.parametrize(
    ("predicted_frame", "predicted_time", "reference_frame", "reference_time"),
    [(10.5, 0.37, 10.25, 0.31), (10.25, 0.31, 10.5, 0.37)],
)
def test_fractional_errors_use_absolute_frames_and_actual_timestamps(
    predicted_frame, predicted_time, reference_frame, reference_time
):
    row = evaluate_result(
        _result([predicted_frame], [predicted_time]),
        _reference([reference_frame], [reference_time]),
        tolerance_frames=0.25,
    )
    assert row["timing_errors_frames"] == pytest.approx([0.25])
    assert row["timing_errors_sec"] == pytest.approx([0.06])
    assert row["mean_timing_error_frames"] == pytest.approx(0.25)
    assert row["mean_timing_error_sec"] == pytest.approx(0.06)
    assert row["clip_id"] == "clip"
    assert row["source"] == "synthetic"
    assert row["status"] == "bounce_detected"
    assert row["split"] == "dev"
    assert row["group_id"] == "scene1"
    assert row["n_predicted_events"] == row["n_reference_events"] == 1


@pytest.mark.parametrize(
    ("field", "value"), [("clip_id", "other"), ("fps", 29.97), ("n_frames", 101)]
)
def test_incompatible_reference_metadata_is_rejected(field, value):
    reference = replace(_reference([10]), **{field: value})
    with pytest.raises(ValueError, match=field):
        evaluate_result(_result([10]), reference)


def test_unknown_positive_retains_all_false_negatives():
    row = evaluate_result(_result([], status="unknown"), _reference([10, 20]))
    assert row["unknown"] is True
    assert row["negative_clip"] is False
    assert row["correct_negative_clip"] is False
    assert row["false_positive_clip"] is False
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 2)
    assert row["precision"] is None
    assert row["recall"] == row["f1"] == 0.0
    assert row["timing_errors_frames"] == row["timing_errors_sec"] == []
    assert row["mean_timing_error_frames"] is None
    assert row["mean_timing_error_sec"] is None


def test_unknown_negative_is_not_a_correct_negative():
    row = evaluate_result(_result([], status="unknown"), _reference([]))
    assert row["unknown"] is True
    assert row["negative_clip"] is True
    assert row["correct_negative_clip"] is False
    assert row["false_positive_clip"] is False
    assert row["precision"] is row["recall"] is row["f1"] is None
    summary = summarize([row])
    assert summary["prediction_coverage"] == 0.0
    assert summary["n_negative_clips"] == summary["n_unknown_clips"] == 1
    assert summary["n_correct_negative_clips"] == 0


def test_confirmed_negative_has_no_undefined_metric_nan():
    row = evaluate_result(_result([]), _reference([]))
    assert row["unknown"] is False
    assert row["negative_clip"] is True
    assert row["correct_negative_clip"] is True
    assert row["false_positive_clip"] is False
    assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 0)
    assert row["precision"] is row["recall"] is row["f1"] is None
    assert row["mean_timing_error_frames"] is row["mean_timing_error_sec"] is None
    json.dumps(row, allow_nan=False)


def test_events_on_negative_clip_are_false_positives():
    row = evaluate_result(_result([10, 20]), _reference([]))
    assert row["negative_clip"] is True
    assert row["false_positive_clip"] is True
    assert row["correct_negative_clip"] is False
    assert (row["tp"], row["fp"], row["fn"]) == (0, 2, 0)
    assert row["precision"] == row["f1"] == 0.0
    assert row["recall"] is None


def test_false_positive_event_on_positive_clip_is_not_negative_clip_error():
    row = evaluate_result(_result([10, 50]), _reference([10]))
    assert row["fp"] == 1
    assert row["negative_clip"] is row["false_positive_clip"] is False


@pytest.mark.parametrize("predicted", [[], [80]])
def test_no_matches_have_no_timing_means(predicted):
    row = evaluate_result(_result(predicted), _reference([10, 20]))
    assert (row["tp"], row["fp"], row["fn"]) == (0, len(predicted), 2)
    assert row["precision"] == (0.0 if predicted else None)
    assert row["recall"] == row["f1"] == 0.0
    assert row["timing_errors_frames"] == row["timing_errors_sec"] == []
    assert row["mean_timing_error_frames"] is row["mean_timing_error_sec"] is None
    summary = summarize([row])
    assert summary["mean_timing_error_frames"] is summary["mean_timing_error_sec"] is None
    assert summary["fn"] == 2
    assert summary["prediction_coverage"] == 1.0
    json.dumps(summary, allow_nan=False)


def test_summary_pools_counts_and_weights_errors_by_actual_matches():
    rows = [
        evaluate_result(_result([11], [0.40]), _reference([10], [0.35])),
        evaluate_result(
            _result([20, 30, 40], [0.70, 1.05, 1.35]),
            _reference([20, 30, 40], [0.69, 1.02, 1.31]),
        ),
        evaluate_result(_result([], status="unknown"), _reference([60, 70])),
        evaluate_result(_result([]), _reference([])),
        evaluate_result(_result([80]), _reference([])),
    ]
    summary = summarize(rows)
    assert summary["n_clips"] == 5
    assert summary["n_unknown_clips"] == 1
    assert summary["n_negative_clips"] == 2
    assert summary["n_false_positive_clips"] == 1
    assert summary["n_correct_negative_clips"] == 1
    assert summary["prediction_coverage"] == pytest.approx(0.8)
    assert (summary["tp"], summary["fp"], summary["fn"]) == (4, 1, 2)
    assert summary["precision"] == pytest.approx(4 / 5)
    assert summary["recall"] == pytest.approx(4 / 6)
    assert summary["f1"] == pytest.approx(8 / 11)
    assert summary["mean_timing_error_frames"] == pytest.approx(1 / 4)
    assert summary["mean_timing_error_sec"] == pytest.approx(0.13 / 4)
    json.dumps(summary, allow_nan=False)


def test_empty_summary_preserves_counts_and_undefined_metrics():
    assert summarize([]) == {
        "n_clips": 0,
        "n_unknown_clips": 0,
        "n_negative_clips": 0,
        "n_false_positive_clips": 0,
        "n_correct_negative_clips": 0,
        "prediction_coverage": None,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "precision": None,
        "recall": None,
        "f1": None,
        "mean_timing_error_frames": None,
        "mean_timing_error_sec": None,
    }


def test_comparison_keeps_missed_events_and_pairs_only_common_identities():
    reference = _reference([10.25, 20.9])
    baseline, piecewise = _result([10, 20]), _result([10.2])
    report = compare_methods({"baseline": [baseline], "piecewise": [piecewise]}, [reference])
    assert report["n_reference_events"] == 2
    assert report["methods"]["baseline"]["tp"] == 2
    assert report["methods"]["piecewise"]["fn"] == 1
    assert report["n_common_matched_events"] == 1
    assert report["common_matched_timing"]["baseline"]["mean_error_frames"] == pytest.approx(0.25)
    assert report["common_matched_timing"]["piecewise"]["mean_error_frames"] == pytest.approx(0.05)


def test_unknown_method_does_not_disappear_from_comparison():
    report = compare_methods({"baseline": [_result([10])], "piecewise": [_result([], status="unknown")]},
                             [_reference([10])])
    assert report["methods"]["piecewise"]["fn"] == 1
    assert report["methods"]["piecewise"]["prediction_coverage"] == 0
    assert report["n_common_matched_events"] == 0
    assert report["common_matched_timing"]["baseline"]["mean_error_frames"] is None
    assert report["common_matched_timing"]["piecewise"]["mean_error_frames"] is None


def test_comparison_rejects_unfair_or_duplicated_clip_sets():
    reference, result = _reference([10]), _result([10])
    with pytest.raises(ValueError, match="same unique clips"):
        compare_methods({"baseline": [result], "piecewise": []}, [reference])
    with pytest.raises(ValueError, match="same unique clips"):
        compare_methods({"baseline": [result, result], "piecewise": [result]}, [reference])
    with pytest.raises(ValueError, match="duplicate reference"):
        compare_methods({"baseline": [result], "piecewise": [result]}, [reference, reference])
