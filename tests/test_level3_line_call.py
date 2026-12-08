from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from level1.io_schema import Level1Result
from level1.uncertainty import UncertaintyMap
from level3.call_schema import ContactReview, ContactReviews, REQUIRED_ERRORS, placement_fingerprint
from level3.contact import BallMeasurements, BallObservation
from level3.court import load_court_context
from level3.io_schema import BounceEvent, BounceResult
from level3.line_call import call_events
from level3.placement import main, project_events


def _case(tmp_path, positions=((5.0, 12.0),), *, sigma=1.0, perp=None):
    h = np.array([[.01, 0., -1.], [0., .04, -1.], [0., 0., 1.]])
    perpendicular = min(sigma, .5) if perp is None else perp
    xs, ys = np.array([-1., 0., 5., 12.]), np.array([-1., 0., 12., 25.])
    shape, pixel_noise = (len(ys), len(xs)), (0. if sigma == 0 else 1.)
    umap = UncertaintyMap(pixel_noise, xs, ys, np.full(shape, sigma), np.full(shape, perpendicular),
                          np.array([[5., 0.], [5., 23.77], [1.37, 12.], [9.6, 12.]]), np.arange(4),
                          np.full(4, sigma), np.full(4, perpendicular), 100)
    umap.save(tmp_path / "map.npz")
    path = Level1Result("linecase", "auto", "ok", (1280, 720), h, np.linalg.inv(h), static_check=True,
                        uncertainty={"sigma_px_used": pixel_noise, "boundary_sigma_cm": umap.summary(),
                                     "map_file": "map.npz"}).save(tmp_path / "court.json")
    n_frames, events, observations = max(12, 3 * len(positions) + 3), [], []
    for index, (x, y) in enumerate(positions):
        frame = 2 + 3 * index
        u, v = (x + 1) / .01, (y + 1) / .04
        center = (u, v - 4)
        events.append(BounceEvent(float(frame), frame / 30, center, 500., 140.))
        observations.append(BallObservation(frame, frame / 30, (u - 3, v - 8, u + 3, v), 0, "clear"))
    prediction = BounceResult("linecase", 30., n_frames, "synthetic", "bounce_detected", events=events,
                              n_detected=n_frames)
    measurements = BallMeasurements("linecase", 30., n_frames, (1280, 720),
                                    "synthetic_ground_truth", "synthetic_render", tuple(observations))
    context = load_court_context(path, expected_clip_id="linecase")
    placements = project_events(prediction, context, measurements)
    return placements, context, prediction, measurements, path


def _reviews(placements, *, padding=0.):
    rows = []
    for candidate in placements["events"]:
        u, v = candidate["contact"]["image_xy_px"]
        rows.append(ContactReview(candidate["event_index"], "confirmed", (u - padding, v - padding, u + padding, v + padding),
                                  REQUIRED_ERRORS, "Known synthetic point contact and stated bounds; not real-video evidence"))
    return ContactReviews(placements["clip_id"], placement_fingerprint(placements),
                          "synthetic_ground_truth", "synthetic_render", tuple(rows))


@pytest.mark.parametrize("position, expected", [
    ((1.50, 12), "in"), ((1.20, 12), "out"), ((1.375, 12), "too_close_to_call"), ((1.365, 12), "too_close_to_call"),
    ((9.45, 12), "in"), ((9.75, 12), "out"), ((9.595, 12), "too_close_to_call"), ((9.605, 12), "too_close_to_call"),
    ((5, .20), "in"), ((5, -.20), "out"), ((5, .005), "too_close_to_call"), ((5, -.005), "too_close_to_call"),
    ((5, 23.57), "in"), ((5, 23.97), "out"), ((5, 23.765), "too_close_to_call"), ((5, 23.775), "too_close_to_call"),
    ((1.36, -.01), "too_close_to_call"), ((1.1, -.25), "out"), ((.5, 12), "out"),
])
def test_all_singles_outer_boundaries_and_corners(tmp_path, position, expected):
    placements, context, *_ = _case(tmp_path, (position,))
    result = call_events(placements, context, _reviews(placements))
    assert result["events"][0]["status"] == expected
    assert result["events"][0]["region_projection"]["geometry_band_cm"] == pytest.approx(2.)


@pytest.mark.parametrize("position", [(1.37, 12), (9.6, 12), (5, 0), (5, 23.77),
                                      (1.37, 0), (9.6, 0), (1.37, 23.77), (9.6, 23.77)])
def test_exact_zero_error_point_on_any_outer_line_or_corner_is_in(tmp_path, position):
    placements, context, *_ = _case(tmp_path, (position,), sigma=0)
    result = call_events(placements, context, _reviews(placements))
    assert result["events"][0]["status"] == "in"


@pytest.mark.parametrize("position,expected", [((5, .01), "in"), ((5, -.01), "out"),
                                              ((5, -.000001), "out")])
def test_outer_edge_not_paint_center_or_ball_radius_sets_the_rule(tmp_path, position, expected):
    placements, context, *_ = _case(tmp_path, (position,), sigma=0)
    assert call_events(placements, context, _reviews(placements))["events"][0]["status"] == expected


@pytest.mark.parametrize("position,expected", [((5, .02), "in"), ((5, -.02), "too_close_to_call"),
                                              ((5, 0), "too_close_to_call")])
def test_uncertainty_touching_line_is_in_only_when_entire_region_is_inside(tmp_path, position, expected):
    placements, context, *_ = _case(tmp_path, (position,))
    assert call_events(placements, context, _reviews(placements))["events"][0]["status"] == expected


def test_non_geometry_envelope_can_refuse_a_geometrically_exact_point(tmp_path):
    placements, context, *_ = _case(tmp_path, ((5, .03),), sigma=0)
    assert call_events(placements, context, _reviews(placements))["events"][0]["status"] == "in"
    widened = call_events(placements, context, _reviews(placements, padding=1.))
    assert widened["events"][0]["status"] == "too_close_to_call"
    assert widened["events"][0]["boundary_intervals_cm"]["far_baseline"] == pytest.approx([-1., 7.])


def test_nearest_boundary_sigma_is_not_total_directional_uncertainty(tmp_path):
    placements, context, *_ = _case(tmp_path, ((5, .03),), sigma=4, perp=.5)
    assert placements["events"][0]["projection"]["geometry_band_2sigma_cm"] == 1
    result = call_events(placements, context, _reviews(placements))
    event = result["events"][0]
    assert event["status"] == "too_close_to_call"
    assert event["region_projection"]["geometry_band_cm"] == 8
    assert event["boundary_intervals_cm"]["far_baseline"] == pytest.approx([-5., 11.])


def test_increasing_geometry_band_abstains_instead_of_reversing_a_call(tmp_path):
    placements, context, *_ = _case(tmp_path, ((5, .015),))
    reviews = _reviews(placements)
    assert call_events(placements, context, reviews, k_sigma=1)["events"][0]["status"] == "in"
    assert call_events(placements, context, reviews, k_sigma=2)["events"][0]["status"] == "too_close_to_call"


@pytest.mark.parametrize("change,reason", [
    ({"ground_contact": "rejected"}, "not_ground_contact"),
    ({"ground_contact": "uncertain"}, "ground_contact_uncertain"),
    ({"contact_region_px": None}, "missing_non_geometry_bounds"),
    ({"covered_errors": ("tracking", "ball_bottom", "bounce_time")}, "incomplete_error_budget"),
    ({"contact_region_px": (0., 0., 1., 1.)}, "contact_estimate_outside_reviewed_region"),
])
def test_unreliable_contact_or_incomplete_error_budget_never_gets_a_call(tmp_path, change, reason):
    placements, context, *_ = _case(tmp_path)
    reviews = _reviews(placements)
    reviews = replace(reviews, reviews=(replace(reviews.reviews[0], **change),))
    result = call_events(placements, context, reviews)
    assert result["events"][0]["status"] == "unknown" and result["n_called"] == 0
    assert result["events"][0]["reason"] == reason


def test_geometry_only_and_absent_individual_reviews_abstain(tmp_path):
    placements, context, *_ = _case(tmp_path)
    absent = call_events(placements, context)
    empty = call_events(placements, context, replace(_reviews(placements), reviews=()))
    assert absent["events"][0]["reason"] == empty["events"][0]["reason"] == "missing_contact_review"
    assert absent["status"] == empty["status"] == "abstained"


@pytest.mark.parametrize("region", [(-1., 0., 700., 400.), (0., 0., 700., 719.)])
def test_out_of_image_or_map_envelope_is_unknown_not_clamped(tmp_path, region):
    placements, context, *_ = _case(tmp_path)
    reviews = _reviews(placements)
    reviews = replace(reviews, reviews=(replace(reviews.reviews[0], contact_region_px=region),))
    result = call_events(placements, context, reviews)
    assert result["events"][0]["status"] == "unknown" and result["n_called"] == 0


def test_changed_calibration_cannot_reinterpret_an_old_contact_review(tmp_path):
    placements, context, *_ = _case(tmp_path, ((1.2, 12),))
    reviews = _reviews(placements)
    assert call_events(placements, context, reviews)["events"][0]["status"] == "out"
    r = Level1Result.load(tmp_path / "court.json")
    h = r.H_img2court.copy(); h[0, 2] += .5
    replace(r, H_img2court=h, H_court2img=np.linalg.inv(h)).save(tmp_path / "updated-court.json")
    updated = load_court_context(tmp_path / "updated-court.json", expected_clip_id="linecase")
    assert updated.project(placements["events"][0]["contact"]["image_xy_px"]).court_xy_m[0] > 1.37
    result = call_events(placements, updated, reviews)
    assert result["events"][0]["status"] == "unknown"
    assert result["events"][0]["reason"] == "calibration_provenance_mismatch"


def test_missing_court_does_not_upgrade_previously_projected_candidate(tmp_path):
    placements, context, *_ = _case(tmp_path)
    unavailable = load_court_context(tmp_path / "absent.json", expected_clip_id="linecase")
    assert call_events(placements, unavailable, _reviews(placements))["events"][0]["status"] == "unknown"


@pytest.mark.parametrize("change", [{"placement_fingerprint": "0" * 64}, {"clip_id": "different"},
                                     {"source": "manual_review", "domain": "real_video"}])
def test_stale_wrong_clip_or_wrong_domain_reviews_fail_instead_of_reusing_evidence(tmp_path, change):
    placements, context, *_ = _case(tmp_path)
    with pytest.raises(ValueError):
        call_events(placements, context, replace(_reviews(placements), **change))


@pytest.mark.parametrize("status,reason,expected", [("unknown", "track_discontinuity", "unknown"),
                                                    ("no_bounce", None, "no_candidates")])
def test_empty_upstream_unknown_is_not_relabelled_as_no_candidates(tmp_path, status, reason, expected):
    _, context, *_ = _case(tmp_path)
    empty = BounceResult("linecase", 30, 12, "tracker", status, reason=reason)
    placements = project_events(empty, context)
    result = call_events(placements, context)
    assert result["status"] == expected and result["events"] == [] and result["n_called"] == 0
    if status == "unknown":
        assert result["reason"] == "track_discontinuity"


def test_mixed_decisions_keep_all_candidates_and_all_abstentions(tmp_path):
    placements, context, *_ = _case(tmp_path, ((5, 12), (1.2, 12), (5, .005), (5, 20)))
    reviews = _reviews(placements)
    result = call_events(placements, context, replace(reviews, reviews=reviews.reviews[:3]))
    assert result["counts"] == {"in": 1, "out": 1, "too_close_to_call": 1, "unknown": 1}
    assert result["n_candidates"] == 4 and result["n_called"] == 2
    assert [row["event_index"] for row in result["events"]] == [0, 1, 2, 3]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("k", [0, -1, True, float("nan"), float("inf")])
def test_invalid_geometry_multiplier_is_rejected(tmp_path, k):
    placements, context, *_ = _case(tmp_path)
    with pytest.raises(ValueError):
        call_events(placements, context, _reviews(placements), k_sigma=k)


def _cli_inputs(tmp_path):
    _, _, prediction, measurements, court_path = _case(tmp_path)
    event_path = prediction.save(tmp_path / "events.json")
    boxes = tmp_path / "boxes.json"; boxes.write_text(json.dumps(asdict(measurements)))
    return ["--events", str(event_path), "--court-result", str(court_path), "--measurements", str(boxes)], boxes


def test_cli_review_binding_survives_fresh_output_and_publishes_usable_paths(tmp_path):
    args, _ = _cli_inputs(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    main(args + ["--output", str(first)])
    initial = json.loads((first / "line-calls.json").read_text())
    assert initial["counts"]["unknown"] == 1 and initial["n_called"] == 0
    placements = json.loads((first / "placements.json").read_text())
    review_path = tmp_path / "reviews.json"; review_path.write_text(json.dumps(asdict(_reviews(placements))))
    main(args + ["--contact-reviews", str(review_path), "--output", str(second)])
    calls = json.loads((second / "line-calls.json").read_text())
    assert calls["events"][0]["status"] == "in" and calls["n_called"] == 1
    assert calls["placement_fingerprint"] == initial["placement_fingerprint"]
    assert calls["input_files"]["placements"]["path"] == str(second / "placements.json")
    before = (second / "line-calls.json").read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        main(args + ["--contact-reviews", str(review_path), "--output", str(second)])
    assert (second / "line-calls.json").read_bytes() == before


def test_changed_measurements_reject_stale_review_and_publish_no_partial_files(tmp_path):
    args, boxes = _cli_inputs(tmp_path)
    first = tmp_path / "first"; main(args + ["--output", str(first)])
    placements = json.loads((first / "placements.json").read_text())
    review_path = tmp_path / "reviews.json"; review_path.write_text(json.dumps(asdict(_reviews(placements))))
    changed = json.loads(boxes.read_text()); changed["observations"][0]["bbox_xyxy"][3] += 2
    boxes.write_text(json.dumps(changed))
    second = tmp_path / "second"
    with pytest.raises(ValueError, match="different placement"):
        main(args + ["--contact-reviews", str(review_path), "--output", str(second)])
    assert not second.exists()


@pytest.mark.parametrize("field,value", [
    ("status", "unknown"), ("n_candidates", 99), ("frame_space", "original"),
    ("units", {"image": "pixels", "court": "centimeters", "geometry_uncertainty": "centimeters"}),
])
def test_malformed_placement_status_counts_timeline_and_units_are_rejected(tmp_path, field, value):
    placements, context, *_ = _case(tmp_path)
    placements[field] = value
    with pytest.raises(ValueError):
        call_events(placements, context)


def test_missing_requested_reviews_are_unknown_not_zero_error(tmp_path):
    args, _ = _cli_inputs(tmp_path)
    output = tmp_path / "output"
    main(args + ["--contact-reviews", str(tmp_path / "absent.json"), "--output", str(output)])
    calls = json.loads((output / "line-calls.json").read_text())
    assert calls["review_input_error"] == "missing_contact_review_file"
    assert calls["n_called"] == 0 and calls["events"][0]["reason"] == "missing_contact_review"
