from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from level3.contact import BallMeasurements, BallObservation, estimate_contact_pixel
from level3.io_schema import BounceEvent


def _observation(frame=2, t_sec=0.2, *, center=(40.0, 50.0), radius=4.0,
                 half_width=3.0, track_id=7, quality="clear"):
    x, y = center
    return BallObservation(frame, t_sec, (x - half_width, y - radius,
                                        x + half_width, y + radius), track_id, quality)


def _measurements(*observations, **kwargs):
    fields = dict(clip_id="clip", fps=30.0, n_frames=10, image_size=(100, 100),
                  source="manual", domain="real_video", observations=observations)
    fields.update(kwargs)
    return BallMeasurements(**fields)


def _event(frame=2.0, t_sec=0.2, center=(40.0, 50.0)):
    return BounceEvent(frame, t_sec, center, 100.0, 100.0)


def test_measured_vertical_radius_corrects_fitted_center_not_box_center():
    measurements = _measurements(_observation(center=(41.0, 51.0), radius=4.5))
    estimate = estimate_contact_pixel(_event(), measurements)
    assert estimate.status == "estimated"
    assert estimate.image_xy_px == (40.0, 54.5)
    assert estimate.radius_y_px == 4.5
    assert estimate.image_xy_px != (41.0, 55.5)
    assert estimate.support_frames == (2,)
    assert estimate.measurement_source == "manual"


def test_width_is_not_used_as_area_or_fixed_radius_proxy():
    event = _event()
    narrow = estimate_contact_pixel(event, _measurements(_observation(half_width=1, radius=3)))
    wide = estimate_contact_pixel(event, _measurements(_observation(half_width=15, radius=3)))
    taller = estimate_contact_pixel(event, _measurements(_observation(half_width=1, radius=7)))
    assert narrow.image_xy_px == wide.image_xy_px == (40.0, 53.0)
    assert taller.image_xy_px == (40.0, 57.0)


def test_fractional_candidate_uses_nonuniform_seconds_not_nominal_fps_or_nearest_box():
    measurements = _measurements(
        _observation(1, 0.07, center=(30.0, 40.0), radius=2),
        _observation(2, 0.2, center=(40.0, 50.0), radius=4),
        _observation(3, 0.6, center=(48.0, 54.0), radius=12))
    estimate = estimate_contact_pixel(_event(2.25, 0.3, (42.0, 51.0)), measurements)
    assert estimate.status == "estimated"
    assert estimate.radius_y_px == pytest.approx(6.0)
    assert estimate.image_xy_px == pytest.approx((42.0, 57.0))
    assert estimate.support_frames == (2, 3)


def test_tolerated_clock_residual_still_interpolates_size_and_center_by_actual_time():
    measurements = _measurements(
        _observation(2, 0.2, center=(40.0, 50.0), radius=2),
        _observation(3, 0.6, center=(48.0, 54.0), radius=10))
    # Frame interpolation predicts .3 seconds. The tolerated .001-second
    # residual must not be silently discarded in the size/center interpolation.
    alpha = (0.301 - 0.2) / (0.6 - 0.2)
    center = (40 + 8 * alpha, 50 + 4 * alpha)
    estimate = estimate_contact_pixel(_event(2.25, 0.301, center), measurements,
                                      center_tolerance_px=0.000001)
    assert estimate.status == "estimated"
    assert estimate.radius_y_px == pytest.approx(4.02)
    assert estimate.image_xy_px == pytest.approx((center[0], center[1] + 4.02))


def test_missing_size_evidence_is_unknown_not_zero_radius():
    estimate = estimate_contact_pixel(_event(), _measurements())
    assert estimate.status == "unknown"
    assert "missing" in estimate.reason
    assert estimate.radius_y_px is None
    assert estimate.image_xy_px is None


@pytest.mark.parametrize("frame,time", [(1.5, 0.15), (3.5, 0.35)])
def test_fractional_candidates_cannot_extrapolate(frame, time):
    estimate = estimate_contact_pixel(_event(frame, time), _measurements(_observation()))
    assert estimate.status == "unknown"
    assert "bracketing" in estimate.reason


def test_missing_integer_frame_cannot_borrow_another_frames_radius():
    measurements = _measurements(_observation(1, 0.1), _observation(3, 0.3))
    estimate = estimate_contact_pixel(_event(), measurements, max_gap_frames=2)
    assert estimate.status == "unknown"
    assert "exact_frame" in estimate.reason


@pytest.mark.parametrize("quality", ["blurred", "occluded", "uncertain"])
@pytest.mark.parametrize("fractional", [False, True])
def test_any_unclear_support_prevents_size_claim(quality, fractional):
    rows = [_observation(quality=quality)]
    event = _event()
    if fractional:
        rows.append(_observation(3, 0.3))
        event = _event(2.5, 0.25)
    estimate = estimate_contact_pixel(event, _measurements(*rows))
    assert estimate.status == "unknown"
    assert "quality" in estimate.reason
    assert estimate.image_xy_px is None


@pytest.mark.parametrize("bbox", [(0, 46, 43, 54), (37, 0, 43, 54),
                                  (37, 46, 99, 54), (37, 46, 43, 99)])
def test_boxes_touching_any_image_edge_are_clipped_not_valid_radius(bbox):
    measurements = _measurements(replace(_observation(), bbox_xyxy=bbox))
    estimate = estimate_contact_pixel(_event(), measurements, center_tolerance_px=100)
    assert estimate.status == "unknown"
    assert "clipped" in estimate.reason


def test_clipped_second_bracket_is_not_ignored():
    measurements = _measurements(_observation(),
                                replace(_observation(3, 0.3), bbox_xyxy=(37, 46, 43, 99)))
    estimate = estimate_contact_pixel(_event(2.5, 0.25), measurements)
    assert estimate.status == "unknown"
    assert "clipped" in estimate.reason


def test_sparse_measurements_require_explicit_gap_permission():
    measurements = _measurements(_observation(2, 0.2, radius=2),
                                _observation(4, 0.4, radius=6))
    event = _event(2.5, 0.25)
    rejected = estimate_contact_pixel(event, measurements)
    assert rejected.status == "unknown"
    assert "gap" in rejected.reason
    accepted = estimate_contact_pixel(event, measurements, max_gap_frames=2)
    assert accepted.status == "estimated"
    assert accepted.radius_y_px == pytest.approx(3.0)


def test_track_switch_cannot_interpolate_between_different_balls():
    measurements = _measurements(_observation(), _observation(3, 0.3, track_id=8))
    estimate = estimate_contact_pixel(_event(2.5, 0.25), measurements)
    assert estimate.status == "unknown"
    assert "track_switch" in estimate.reason


@pytest.mark.parametrize("frame,time", [(2.0, 0.21), (2.5, 0.2), (2.5, 0.35), (2.5, 0.251)])
def test_candidate_frame_and_clock_must_agree_with_local_measurements(frame, time):
    measurements = _measurements(_observation(), _observation(3, 0.3))
    estimate = estimate_contact_pixel(_event(frame, time), measurements,
                                      timestamp_tolerance_sec=0.0001)
    assert estimate.status == "unknown"
    assert "timestamp" in estimate.reason


def test_clock_tolerance_never_permits_time_extrapolation():
    measurements = _measurements(_observation(), _observation(3, 0.3))
    estimate = estimate_contact_pixel(_event(2.01, 0.199), measurements,
                                      timestamp_tolerance_sec=0.1)
    assert estimate.status == "unknown"
    assert "timestamp" in estimate.reason


@pytest.mark.parametrize("fractional", [False, True])
def test_wrong_fitted_center_is_unknown_even_with_clear_boxes(fractional):
    measurements = _measurements(_observation(), _observation(3, 0.3))
    event = _event(2.5 if fractional else 2, 0.25 if fractional else 0.2, (50.0, 50.0))
    estimate = estimate_contact_pixel(event, measurements)
    assert estimate.status == "unknown"
    assert "center_mismatch" in estimate.reason


def test_center_tolerance_is_euclidean_not_per_axis():
    estimate = estimate_contact_pixel(_event(center=(44.0, 54.0)),
                                      _measurements(_observation()), center_tolerance_px=5)
    assert estimate.status == "unknown"
    assert "center_mismatch" in estimate.reason


def test_exact_sample_does_not_require_clear_neighbor_or_matching_neighbor_track():
    measurements = _measurements(_observation(),
                                _observation(3, 0.3, quality="uncertain", track_id=8))
    estimate = estimate_contact_pixel(_event(), measurements, max_gap_frames=0)
    assert estimate.status == "estimated"
    assert estimate.support_frames == (2,)


@pytest.mark.parametrize("field,value", [("max_gap_frames", -1), ("max_gap_frames", 1.5),
                                         ("max_gap_frames", True),
                                         ("center_tolerance_px", -1),
                                         ("center_tolerance_px", float("nan")),
                                         ("center_tolerance_px", True),
                                         ("timestamp_tolerance_sec", -1),
                                         ("timestamp_tolerance_sec", float("inf")),
                                         ("timestamp_tolerance_sec", "0.2")])
def test_invalid_estimation_tolerances_raise(field, value):
    with pytest.raises(ValueError):
        estimate_contact_pixel(_event(), _measurements(_observation()), **{field: value})


@pytest.mark.parametrize("field,value", [("frame", True), ("frame", 2.5), ("frame", -1),
                                         ("t_sec", float("nan")), ("t_sec", -0.1),
                                         ("track_id", True), ("track_id", 1.5),
                                         ("track_id", -1), ("quality", "good"),
                                         ("bbox_xyxy", (37, 46, 43, float("inf"))),
                                         ("bbox_xyxy", (37, 46, 37, 54)),
                                         ("bbox_xyxy", (43, 46, 37, 54)),
                                         ("bbox_xyxy", (37, 54, 43, 46)),
                                         ("bbox_xyxy", (-1, 46, 43, 54)),
                                         ("bbox_xyxy", (True, 46, 43, 54)),
                                         ("bbox_xyxy", (37, 46, 43))])
def test_invalid_observation_values_are_rejected(field, value):
    with pytest.raises(ValueError):
        replace(_observation(), **{field: value})


@pytest.mark.parametrize("field,value", [("clip_id", ""), ("fps", 0), ("fps", float("inf")),
                                         ("fps", True), ("n_frames", -1), ("n_frames", 3.5),
                                         ("n_frames", True), ("image_size", (100.0, 100)),
                                         ("image_size", (100, 0)), ("image_size", (100,)),
                                         ("source", "tracker"), ("domain", "unknown"),
                                         ("frame_space", "original"),
                                         ("schema_version", "2.0")])
def test_invalid_measurement_metadata_is_rejected(field, value):
    with pytest.raises(ValueError):
        _measurements(_observation(), **{field: value})


def test_synthetic_truth_cannot_masquerade_as_real_measurement():
    with pytest.raises(ValueError, match="real_video"):
        _measurements(_observation(), source="synthetic_ground_truth")
    synthetic = _measurements(_observation(), source="synthetic_ground_truth", domain="synthetic_render")
    assert estimate_contact_pixel(_event(), synthetic).measurement_source == "synthetic_ground_truth"


@pytest.mark.parametrize("rows", [(_observation(), _observation()),
                                  (_observation(3, 0.3), _observation()),
                                  (_observation(), _observation(3, 0.2)),
                                  (_observation(), _observation(3, 0.1)),
                                  (_observation(10, 1.0),)])
def test_duplicate_unordered_or_out_of_timeline_samples_are_rejected(rows):
    with pytest.raises(ValueError):
        _measurements(*rows)


def test_outside_pixel_center_extrema_are_invalid_not_silently_clipped():
    with pytest.raises(ValueError, match="pixel-center"):
        _measurements(replace(_observation(), bbox_xyxy=(37, 46, 100, 54)))


def test_loaded_measurements_preserve_real_quality_size_and_prediction_timeline(tmp_path):
    expected = _measurements(_observation())
    path = tmp_path / "boxes.json"
    path.write_text(json.dumps(asdict(expected)), encoding="utf-8")
    restored = BallMeasurements.load(path)
    assert estimate_contact_pixel(_event(), restored).image_xy_px == (40.0, 54.0)
    assert restored == expected
    with pytest.raises(FrozenInstanceError):
        restored.fps = 60
    with pytest.raises(FrozenInstanceError):
        restored.observations[0].quality = "uncertain"


@pytest.mark.parametrize("field", ["schema_version", "clip_id", "fps", "n_frames", "image_size",
                                  "source", "domain", "frame_space", "observations"])
def test_measurement_json_requires_all_explicit_metadata(tmp_path, field):
    payload = asdict(_measurements(_observation()))
    del payload[field]
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        BallMeasurements.load(path)


@pytest.mark.parametrize("mutation", ["original_frames", "extra_metadata", "extra_observation",
                                     "missing_quality", "nonobject_observation", "nonarray_observations",
                                     "nonfinite_json"])
def test_measurement_loader_rejects_ambiguous_or_malformed_payloads(tmp_path, mutation):
    payload = asdict(_measurements(_observation()))
    if mutation == "original_frames":
        payload["frame_space"] = "original"
    elif mutation == "extra_metadata":
        payload["bounce_frame"] = 2
    elif mutation == "extra_observation":
        payload["observations"][0]["area"] = 48
    elif mutation == "missing_quality":
        del payload["observations"][0]["quality"]
    elif mutation == "nonobject_observation":
        payload["observations"] = [2]
    elif mutation == "nonarray_observations":
        payload["observations"] = {}
    else:
        payload["observations"][0]["t_sec"] = float("nan")
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        BallMeasurements.load(path)


def test_empty_timeline_has_no_size_evidence_and_cannot_project_candidate():
    estimate = estimate_contact_pixel(_event(), _measurements(n_frames=0))
    assert estimate.status == "unknown"
    assert "frame_out_of_range" in estimate.reason


def test_estimate_cannot_return_bottom_outside_image_from_tolerated_center_residual():
    measurements = _measurements(_observation(center=(40, 95), radius=3))
    estimate = estimate_contact_pixel(_event(center=(40, 98)), measurements)
    assert estimate.status == "unknown"
    assert "out_of_frame" in estimate.reason
