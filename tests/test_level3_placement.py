from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from level1.io_schema import Level1Result
from level1.uncertainty import UncertaintyMap
from level2.io_schema import track_from_labels
from level3.contact import BallMeasurements
from level3.court import load_court_context
from level3.fit import detect_bounces_piecewise
from level3.io_schema import BounceResult
from level3.placement import main, project_events


def _inputs(tmp_path):
    clip_id, fps, n = "synthetic_clip", 30.0, 25
    times = np.arange(n) / fps
    contact_time = 12.35 / fps
    delta = times - contact_time
    velocity = np.where((delta <= 0)[:, None], (30.0, 200.0), (30.0, -250.0))
    xy = np.array([100.0, 126.0]) + velocity * delta[:, None]
    labels = pd.DataFrame({"frame": np.arange(n), "x": xy[:, 0], "y": xy[:, 1]})
    track = track_from_labels(clip_id, labels, fps, source="synthetic")
    prediction = detect_bounces_piecewise(track)
    assert prediction.status == "bounce_detected" and len(prediction.events) == 1
    events = prediction.save(tmp_path / "events.json")
    H = np.diag([0.05, 0.1, 1.0])
    xs, ys = np.array([-1., 0., 6., 12.]), np.array([-1., 0., 13., 25.])
    shape = (len(ys), len(xs))
    umap = UncertaintyMap(
        1.0, xs, ys, np.full(shape, 3.0), np.full(shape, 2.0),
        np.array([[5., 0.], [5., 23.77], [1.37, 12.], [9.6, 12.]]),
        np.arange(4), np.full(4, 3.0), np.full(4, 2.0), 500)
    umap.save(tmp_path / "court_uncertainty.npz")
    court_path = Level1Result(
        clip_id, "auto", "ok", (256, 256), H, np.linalg.inv(H), static_check=True,
        uncertainty={"sigma_px_used": 1.0, "boundary_sigma_cm": umap.summary(),
                     "map_file": "court_uncertainty.npz"}).save(tmp_path / "court.json")
    observations = []
    for frame in (12, 13):
        center = xy[frame]
        observations.append({"frame": frame, "t_sec": float(times[frame]),
                             "bbox_xyxy": [float(center[0] - 4), float(center[1] - 4),
                                           float(center[0] + 4), float(center[1] + 4)],
                             "track_id": 0, "quality": "clear"})
    payload = {"schema_version": "1.0", "clip_id": clip_id, "fps": fps, "n_frames": n,
               "image_size": [256, 256], "frame_space": "prediction",
               "source": "synthetic_ground_truth", "domain": "synthetic_render",
               "observations": observations}
    measurement_path = tmp_path / "boxes.json"
    measurement_path.write_text(json.dumps(payload))
    return prediction, events, court_path, measurement_path, payload


def test_fitted_candidate_measured_radius_and_court_projection_form_a_real_pipeline(tmp_path):
    prediction, _, court_path, measurement_path, _ = _inputs(tmp_path)
    context = load_court_context(court_path, expected_clip_id=prediction.clip_id,
                                 expected_image_size=(256, 256))
    result = project_events(prediction, context, BallMeasurements.load(measurement_path))
    assert result["status"] == "projected_candidates" and result["n_projected"] == 1
    event, = result["events"]
    assert event["frame"] == pytest.approx(12.35, abs=0.03)
    assert event["contact"]["image_xy_px"] == pytest.approx([100, 130], abs=0.05)
    assert event["projection"]["court_xy_m"] == pytest.approx([5, 13], abs=0.005)
    assert event["projection"]["geometry_sigma_perp_cm"] == pytest.approx(2.0)
    assert event["projection"]["geometry_band_2sigma_cm"] == pytest.approx(4.0)
    assert result["uncertainty_scope"] == "court_calibration_only"


def test_center_only_track_cannot_silently_become_a_contact_point(tmp_path):
    prediction, _, court_path, _, _ = _inputs(tmp_path)
    context = load_court_context(court_path, expected_clip_id=prediction.clip_id)
    result = project_events(prediction, context)
    assert result["status"] == "unknown" and result["n_projected"] == 0
    assert result["events"][0]["reason"] == "missing_ball_measurements"
    assert result["events"][0]["projection"] is None


@pytest.mark.parametrize(("status", "reason", "expected"),
                         [("unknown", "track_discontinuity", "unknown"),
                          ("no_bounce", None, "no_candidates")])
def test_empty_event_decisions_remain_distinct_in_placement(tmp_path, status, reason, expected):
    prediction, _, court_path, _, _ = _inputs(tmp_path)
    empty = BounceResult(prediction.clip_id, 30, 25, "tracker", status, reason=reason)
    context = load_court_context(court_path, expected_clip_id=prediction.clip_id)
    result = project_events(empty, context)
    assert result["status"] == expected
    assert result["event_status"] == status
    assert result["events"] == [] and result["n_projected"] == 0
    if status == "unknown":
        assert result["reason"] == "track_discontinuity"


@pytest.mark.parametrize(("field", "value", "message"),
                         [("clip_id", "another_clip", "clip IDs"),
                          ("fps", 25.0, "FPS"), ("n_frames", 26, "frame counts"),
                          ("frame_space", "original", "prediction")])
def test_wrong_measurement_timeline_or_dimensions_are_rejected(tmp_path, field, value, message):
    _, events, court, boxes, payload = _inputs(tmp_path)
    payload[field] = value
    boxes.write_text(json.dumps(payload))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=message):
        main(["--events", str(events), "--court-result", str(court),
              "--measurements", str(boxes), "--output", str(output)])
    assert not output.exists()


def test_wrong_court_dimensions_leave_candidates_unknown(tmp_path):
    _, events, court, boxes, payload = _inputs(tmp_path)
    payload["image_size"] = [512, 512]
    boxes.write_text(json.dumps(payload))
    output = tmp_path / "output"
    main(["--events", str(events), "--court-result", str(court),
          "--measurements", str(boxes), "--output", str(output)])
    result = json.loads((output / "placements.json").read_text())
    assert result["status"] == "unknown" and result["n_projected"] == 0
    assert result["court"]["ready"] is False
    assert result["events"][0]["projection"] is None


def test_cli_reports_independent_ground_reference_errors_and_preserves_existing_results(tmp_path):
    _, events, court, boxes, _ = _inputs(tmp_path)
    references = tmp_path / "ground.json"
    references.write_text(json.dumps({
        "schema_version": "1.0", "clip_id": "synthetic_clip", "image_size": [256, 256],
        "annotation_method": "independent reference pixels and declared court coordinates",
        "points": [{"id": "offset", "image_xy_px": [50, 60], "court_xy_m": [2.4, 6.]},
                   {"id": "contact", "image_xy_px": [100, 130], "court_xy_m": [5., 13.]}]}))
    output = tmp_path / "output"
    args = ["--events", str(events), "--court-result", str(court), "--measurements", str(boxes),
            "--ground-references", str(references), "--output", str(output)]
    assert main(args) == 0
    result_path = output / "placements.json"
    original = result_path.read_bytes()
    result = json.loads(original)
    assert result["events"][0]["projection"]["court_xy_m"] == pytest.approx([5., 13.], abs=0.005)
    check = json.loads((output / "ground-check.json").read_text())
    assert check["n_valid"] == 2
    assert check["max_error_cm"] == pytest.approx(10.)
    assert check["mean_error_cm"] == pytest.approx(5.)
    with pytest.raises(FileExistsError, match="overwrite"):
        main(args)
    assert result_path.read_bytes() == original


def test_caller_rejection_and_missing_measurement_file_are_not_guessed(tmp_path):
    _, events, court, boxes, _ = _inputs(tmp_path)
    rejected = tmp_path / "rejected"
    main(["--events", str(events), "--court-result", str(court), "--measurements", str(boxes),
          "--reject-auto-reason", "known incorrect automatic fit", "--output", str(rejected)])
    result = json.loads((rejected / "placements.json").read_text())
    assert result["status"] == "unknown" and result["n_projected"] == 0
    assert result["court"]["ready"] is False
    missing = tmp_path / "missing"
    main(["--events", str(events), "--court-result", str(court), "--measurements", str(tmp_path / "absent.json"),
          "--output", str(missing)])
    result = json.loads((missing / "placements.json").read_text())
    assert result["events"][0]["reason"] == "missing_ball_measurements"
    assert result["measurement_input_error"] == "missing_measurement_file"
