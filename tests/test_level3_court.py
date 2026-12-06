import hashlib
import json
from dataclasses import asdict

import numpy as np
import pytest

from level1.uncertainty import UncertaintyMap
from level3.court import check_ground_points, load_court_context


H = np.diag([0.01, 0.02, 1.0])


def _calibration(tmp_path, name="auto", *, source="auto", status="ok", h=None, sigma=1.0):
    h = H if h is None else h
    xs, ys = np.array([0.0, 5.0, 10.0]), np.array([0.0, 10.0, 20.0])
    xx, yy = np.meshgrid(xs, ys)
    perp = 2.0 + xx + 0.5 * yy
    map_path = tmp_path / f"{name}_uncertainty.npz"
    UncertaintyMap(sigma, xs, ys, perp + 1.0, perp,
                   np.array([[1.37, 0.0], [1.37, 23.77], [1.37, 10.0], [9.6, 10.0]]),
                   np.arange(4), np.full(4, 4.0), np.full(4, 3.0), 20).save(map_path)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({
        "schema_version": "1.0", "clip_id": "clip", "source": source, "status": status,
        "image_size": [1000, 1000], "H_img2court": h.tolist(),
        "H_court2img": np.linalg.inv(h).tolist(),
        "uncertainty": {"map_file": map_path.name, "sigma_px_used": sigma},
    }))
    return path, map_path


def _result_fields(path, **fields):
    raw = json.loads(path.read_text())
    raw.update(fields)
    path.write_text(json.dumps(raw))


def _map_fields(path, **fields):
    with np.load(path, allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    values.update(fields)
    np.savez(path, **values)


def test_projection_uses_meters_and_geometry_centimeters(tmp_path):
    path, map_path = _calibration(tmp_path)
    court = load_court_context(path, expected_clip_id="clip", expected_image_size=(1000, 1000))
    center, bottom = court.project((250, 200)), court.project((250, 210))
    assert court.ready and court.source == "auto" and court.reason is None
    assert court.bounds_m == (0.0, 10.0, 0.0, 20.0)
    assert center.status == "projected" and center.image_xy_px == (250.0, 200.0)
    assert center.court_xy_m == pytest.approx((2.5, 4.0))
    assert bottom.court_xy_m == pytest.approx((2.5, 4.2))
    assert center.geometry_sigma_perp_cm == pytest.approx(6.5)
    assert center.geometry_band_2sigma_cm == pytest.approx(13.0)
    assert bottom.geometry_sigma_perp_cm == pytest.approx(6.6)
    assert court.provenance["result_path"] == str(path.resolve())
    assert court.provenance["map_path"] == str(map_path.resolve())
    assert court.provenance["result_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert court.provenance["map_sha256"] == hashlib.sha256(map_path.read_bytes()).hexdigest()
    json.dumps({"projection": asdict(bottom), "provenance": court.provenance}, allow_nan=False)


@pytest.mark.parametrize("scale", [1e-250, -1e120, 1e-120])
def test_homogeneous_matrix_scales_do_not_reject_calibration(tmp_path, scale):
    path, _ = _calibration(tmp_path)
    _result_fields(path, H_img2court=(H * scale).tolist(),
                   H_court2img=(np.linalg.inv(H) * -3e80).tolist())
    court = load_court_context(path, expected_clip_id="clip")
    assert court.ready
    assert court.project((250, 200)).court_xy_m == pytest.approx((2.5, 4.0))


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("clip_id", "another_clip", "clip_id"),
    ("clip_id", None, "clip_id"),
    ("image_size", None, "image_size"),
    ("image_size", [1000.5, 1000], "image_size"),
    ("image_size", [0, 1000], "image_size"),
    ("image_size", [True, 1000], "image_size"),
    ("H_img2court", None, "H_img2court"),
    ("H_img2court", np.zeros((3, 3)).tolist(), "singular"),
    ("H_img2court", [[1, 0], [0, 1]], "3x3"),
    ("H_img2court", np.full((3, 3), np.nan).tolist(), "finite"),
    ("H_court2img", np.full((3, 3), np.inf).tolist(), "finite"),
    ("H_court2img", np.eye(3).tolist(), "inconsistent"),
    ("H_court2img", None, "H_court2img"),
    ("status", "auto_failed", "auto_failed"),
    ("status", "low_confidence", "low_confidence"),
    ("uncertainty", None, "uncertainty"),
    ("uncertainty", {"sigma_px_used": 1}, "map_file"),
])
def test_bad_or_missing_calibration_is_unknown(tmp_path, field, value, reason):
    path, _ = _calibration(tmp_path)
    _result_fields(path, **{field: value})
    court = load_court_context(path, expected_clip_id="clip")
    projection = court.project((250, 200))
    assert not court.ready and reason in court.reason
    assert projection.status == "unknown" and projection.reason
    assert projection.court_xy_m is None and projection.geometry_sigma_perp_cm is None


def test_missing_files_fields_and_dimension_mismatch(tmp_path):
    path, map_path = _calibration(tmp_path)
    court = load_court_context(path, expected_clip_id="clip", expected_image_size=(640, 480))
    assert not court.ready and "dimensions" in court.reason
    map_path.unlink()
    assert not load_court_context(path, expected_clip_id="clip").ready
    path.unlink()
    assert not load_court_context(path, expected_clip_id="clip").ready
    missing = load_court_context(None, expected_clip_id="clip")
    assert missing.project((1, 2)).status == "unknown"
    path.write_text('{"schema_version": "1.0"}')
    assert not load_court_context(path, expected_clip_id="clip").ready
    path.write_text("not json")
    assert not load_court_context(path, expected_clip_id="clip").ready


@pytest.mark.parametrize(("field", "value"), [
    ("sigma_px", -1.0), ("sigma_px", np.nan), ("sigma_px", 2.0),
    ("sigma_px", True), ("n_samples", 1), ("n_samples", 2.5),
    ("n_samples", np.inf), ("n_samples", True),
    ("xs", np.array([0.0, 5.0, 5.0])),
    ("xs", np.array([10.0, 5.0, 0.0])),
    ("ys", np.array([0.0, np.inf, 20.0])),
    ("ys", np.array([0.0])),
    ("perp_cm", np.full((3, 3), -0.1)),
    ("total_cm", np.full((3, 3), np.nan)),
    ("perp_cm", np.ones((2, 3))),
    ("boundary_xy", np.full((4, 2), np.inf)),
    ("boundary_xy", np.ones((4, 3))),
    ("boundary_line", np.array([0, 1, 2, -1])),
    ("boundary_line", np.array([0, 1, 2, 4])),
    ("boundary_line", np.array([0, 1, 2, 2])),
    ("boundary_line", np.array([0.0, 1.0, 2.0, 2.5])),
    ("boundary_total_cm", np.array([1.0, 2.0])),
    ("boundary_perp_cm", np.full(4, -1.0)),
])
def test_unusable_uncertainty_maps_are_not_zero_uncertainty(tmp_path, field, value):
    path, map_path = _calibration(tmp_path)
    _map_fields(map_path, **{field: value})
    court = load_court_context(path, expected_clip_id="clip")
    projection = court.project((250, 200))
    assert not court.ready and court.reason
    assert projection.status == "unknown"
    assert projection.geometry_sigma_perp_cm is None


@pytest.mark.parametrize("sigma", [None, -1, float("nan"), True, "1"])
def test_uncertainty_requires_numeric_finite_matching_metadata(tmp_path, sigma):
    path, map_path = _calibration(tmp_path)
    _result_fields(path, uncertainty={"map_file": map_path.name, "sigma_px_used": sigma})
    assert not load_court_context(path, expected_clip_id="clip").ready


def test_missing_map_arrays_and_invalid_archive_are_unknown(tmp_path):
    path, map_path = _calibration(tmp_path)
    np.savez(map_path, sigma_px=1.0)
    assert not load_court_context(path, expected_clip_id="clip").ready
    map_path.write_bytes(b"not an uncertainty map")
    assert not load_court_context(path, expected_clip_id="clip").ready


@pytest.mark.parametrize("map_file", ["../outside.npz", "/absolute/map.npz"])
def test_map_sidecar_must_be_relative_to_result(tmp_path, map_file):
    path, _ = _calibration(tmp_path)
    _result_fields(path, uncertainty={"map_file": map_file, "sigma_px_used": 1.0})
    court = load_court_context(path, expected_clip_id="clip")
    assert not court.ready and "relative" in court.reason


def test_zero_noise_map_is_distinct_from_missing_map(tmp_path):
    path, map_path = _calibration(tmp_path, sigma=0.0)
    _map_fields(map_path, total_cm=np.zeros((3, 3)), perp_cm=np.zeros((3, 3)),
                boundary_total_cm=np.zeros(4), boundary_perp_cm=np.zeros(4))
    projection = load_court_context(path, expected_clip_id="clip").project((250, 200))
    assert projection.status == "projected"
    assert projection.geometry_sigma_perp_cm == 0.0
    assert projection.geometry_band_2sigma_cm == 0.0


def test_grid_coverage_and_image_bounds_are_not_clamped(tmp_path):
    path, _ = _calibration(tmp_path, h=np.diag([0.1, 0.1, 1.0]))
    court = load_court_context(path, expected_clip_id="clip")
    assert court.project((100, 200)).court_xy_m == pytest.approx((10, 20))
    outside = court.project((101, 200))
    assert outside.status == "unknown" and "grid coverage" in outside.reason
    assert outside.court_xy_m is None and outside.geometry_sigma_perp_cm is None
    for pixel in ((-1, 1), (1000, 1), (1, 1000)):
        projection = court.project(pixel)
        assert projection.status == "unknown" and "image pixel bounds" in projection.reason


def test_horizon_is_unknown_even_with_finite_invertible_matrices(tmp_path):
    h = np.array([[0.01, 0, 0], [0, 0.02, 0], [0.001, 0, -0.5]])
    path, _ = _calibration(tmp_path, h=h)
    court = load_court_context(path, expected_clip_id="clip")
    assert court.ready
    projection = court.project((500, 200))
    assert projection.status == "unknown" and "horizon" in projection.reason


def test_rejected_automatic_embedded_manual_h_cannot_borrow_its_map(tmp_path):
    path, _ = _calibration(tmp_path, status="auto_failed")
    _result_fields(path, H_img2court_manual=np.diag([0.02, 0.01, 1.0]).tolist())
    court = load_court_context(path, expected_clip_id="clip")
    assert not court.ready and "manual" in court.reason and "paired" in court.reason
    assert court.project((100, 200)).geometry_sigma_perp_cm is None


def test_paired_manual_fallback_uses_its_own_homography_and_map(tmp_path):
    auto_path, _ = _calibration(tmp_path, status="auto_failed")
    manual_h = np.diag([0.02, 0.01, 1.0])
    _result_fields(auto_path, H_img2court_manual=manual_h.tolist())
    manual_path, manual_map = _calibration(tmp_path, "manual", source="manual", status="auto_failed",
                                           h=manual_h, sigma=3.0)
    _result_fields(manual_path, H_img2court_manual=(-manual_h * 1e100).tolist())
    _map_fields(manual_map, perp_cm=np.full((3, 3), 7.0), total_cm=np.full((3, 3), 8.0))
    court = load_court_context(auto_path, expected_clip_id="clip", manual_path=manual_path)
    projection = court.project((100, 200))
    assert court.ready and court.source == "manual"
    assert projection.court_xy_m == pytest.approx((2.0, 2.0))
    assert projection.geometry_sigma_perp_cm == pytest.approx(7.0)
    assert court.provenance["map_path"] == str(manual_map.resolve())


def test_caller_rejection_is_explicit_and_can_select_manual_pair(tmp_path):
    auto_path, _ = _calibration(tmp_path)
    manual_path, _ = _calibration(tmp_path, "manual", source="manual")
    rejected = load_court_context(auto_path, expected_clip_id="clip", reject_auto_reason="reviewed poor fit")
    assert not rejected.ready and "reviewed poor fit" in rejected.reason
    fallback = load_court_context(auto_path, expected_clip_id="clip", manual_path=manual_path,
                                  reject_auto_reason="reviewed poor fit")
    assert fallback.ready and fallback.source == "manual"
    assert "reviewed poor fit" in fallback.provenance["attempts"][0]["reason"]
    preferred = load_court_context(auto_path, expected_clip_id="clip", manual_path=manual_path)
    assert preferred.ready and preferred.source == "auto"


def test_manual_active_matrix_mismatch_and_wrong_fallback_source_are_unknown(tmp_path):
    manual_path, _ = _calibration(tmp_path, source="manual", status="auto_failed")
    _result_fields(manual_path, H_img2court_manual=np.eye(3).tolist())
    mismatched = load_court_context(manual_path, expected_clip_id="clip")
    assert not mismatched.ready and "pairing" in mismatched.reason
    auto_path, _ = _calibration(tmp_path, "other_auto")
    wrong_source = load_court_context(None, expected_clip_id="clip", manual_path=auto_path)
    assert not wrong_source.ready and "source=manual" in wrong_source.reason


def test_manual_fallback_must_match_primary_image_dimensions(tmp_path):
    auto_path, _ = _calibration(tmp_path, status="auto_failed")
    manual_path, _ = _calibration(tmp_path, "manual", source="manual")
    _result_fields(manual_path, image_size=[640, 480])
    court = load_court_context(auto_path, expected_clip_id="clip", manual_path=manual_path)
    assert not court.ready and "dimensions" in court.reason


def test_independent_ground_annotations_report_measured_errors_not_sigma(tmp_path):
    path, _ = _calibration(tmp_path)
    court = load_court_context(path, expected_clip_id="clip")
    checked = check_ground_points(court, [
        {"id": "first", "image_xy_px": [250, 200], "court_xy_m": [2.53, 4.04]},
        {"id": "second", "image_xy_px": [100, 100], "court_xy_m": [1.06, 2.08]},
        {"id": "outside", "image_xy_px": [1000, 100], "court_xy_m": [1.0, 2.0]},
    ])
    assert checked["status"] == "checked"
    assert checked["n_total"] == 3 and checked["n_valid"] == 2
    assert checked["mean_error_cm"] == pytest.approx(7.5)
    assert checked["max_error_cm"] == pytest.approx(10.0)
    first, second, outside = checked["points"]
    assert first["expected_court_xy_m"] == (2.53, 4.04)
    assert first["projected_court_xy_m"] == pytest.approx((2.5, 4.0))
    assert first["error_cm"] == pytest.approx(5.0)
    assert second["error_cm"] == pytest.approx(10.0)
    assert outside["status"] == "unknown" and outside["error_cm"] is None and outside["reason"]
    exact = check_ground_points(court, [{"id": 0, "image_xy_px": [250, 200], "court_xy_m": [2.5, 4.0]}])
    assert exact["mean_error_cm"] == 0.0


def test_ground_check_preserves_unknown_counts_and_empty_inputs(tmp_path):
    court = load_court_context(None, expected_clip_id="clip")
    checked = check_ground_points(court, [{"id": "reference", "image_xy_px": [250, 200], "court_xy_m": [2.5, 4.0]}])
    assert checked["status"] == "unknown" and checked["reason"]
    assert checked["n_total"] == 1 and checked["n_valid"] == 0
    assert checked["mean_error_cm"] is None and checked["max_error_cm"] is None
    assert checked["points"][0]["status"] == "unknown"
    empty = check_ground_points(court, [])
    assert empty["n_total"] == 0 and empty["n_valid"] == 0 and empty["status"] == "unknown"


@pytest.mark.parametrize("value", [None, "1,2", [1], [1, 2, 3], [True, False], [np.nan, 1], [1, np.inf], ["1", "2"]])
def test_bad_caller_points_raise_value_error(value):
    court = load_court_context(None, expected_clip_id="clip")
    with pytest.raises(ValueError):
        court.project(value)
    with pytest.raises(ValueError):
        check_ground_points(court, [{"id": "bad", "image_xy_px": [1, 2], "court_xy_m": value}])
    with pytest.raises(ValueError):
        check_ground_points(court, [{"id": "bad", "image_xy_px": value, "court_xy_m": [1, 2]}])


def test_missing_reference_fields_raise_value_error():
    court = load_court_context(None, expected_clip_id="clip")
    with pytest.raises(ValueError):
        check_ground_points(court, [{"id": "missing", "image_xy_px": [1, 2]}])
