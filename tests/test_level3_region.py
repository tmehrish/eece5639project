import json
from dataclasses import asdict

import numpy as np
import pytest

from level1.uncertainty import UncertaintyMap
from level3.court import CourtRegionProjection, load_court_context


H = np.diag([0.01, 0.02, 1.0])


def _calibration(tmp_path, *, h=None, xs=None, ys=None, total=None, perp=None,
                 h_scale=1.0, inverse_scale=1.0):
    """Write a synthetic paired Level1 calibration, without Monte Carlo."""
    h = H if h is None else h
    xs = np.array([0.0, 5.0, 10.0]) if xs is None else np.asarray(xs, dtype=float)
    ys = np.array([0.0, 10.0, 20.0]) if ys is None else np.asarray(ys, dtype=float)
    xx, yy = np.meshgrid(xs, ys)
    total = 3.0 + xx + 0.5 * yy if total is None else np.asarray(total, dtype=float)
    perp = 2.0 + xx + 0.5 * yy if perp is None else np.asarray(perp, dtype=float)
    map_path = tmp_path / "synthetic_uncertainty.npz"
    UncertaintyMap(1.0, xs, ys, total, perp,
                   np.array([[1.37, 0.0], [1.37, 23.77], [1.37, 10.0], [9.6, 10.0]]),
                   np.arange(4), np.full(4, 4.0), np.full(4, 3.0), 20).save(map_path)
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps({
        "schema_version": "1.0", "clip_id": "synthetic-region", "source": "auto", "status": "ok",
        "image_size": [1000, 1000], "H_img2court": (h * h_scale).tolist(),
        "H_court2img": (np.linalg.inv(h) * inverse_scale).tolist(),
        "uncertainty": {"map_file": map_path.name, "sigma_px_used": 1.0},
    }))
    return path, map_path


def _context(path):
    return load_court_context(path, expected_clip_id="synthetic-region", expected_image_size=(1000, 1000))


def _assert_unknown(projection, reason):
    assert isinstance(projection, CourtRegionProjection)
    assert projection.status == "unknown" and reason in projection.reason
    assert projection.court_bounds_m is None
    assert projection.geometry_sigma_bound_cm is None
    assert projection.geometry_band_cm is None
    json.dumps(asdict(projection), allow_nan=False)


def test_affine_region_uses_total_geometry_centimeters_and_preserves_point_api(tmp_path):
    path, _ = _calibration(tmp_path)
    court = _context(path)
    region = court.project_region([100, 100, 250, 200], k_sigma=3.0)
    assert isinstance(region, CourtRegionProjection)
    assert region.status == "projected" and region.reason is None
    assert region.image_region_px == (100.0, 100.0, 250.0, 200.0)
    assert region.court_bounds_m == pytest.approx((1.0, 2.5, 2.0, 4.0))
    # All corners lie in one cell whose four controls have a maximum total of 13 cm.
    assert region.geometry_sigma_bound_cm == 13.0
    assert region.geometry_band_cm == 39.0
    assert region.court_source == "auto"
    point = court.project((250, 200))
    assert point.court_xy_m == pytest.approx((2.5, 4.0))
    assert point.geometry_sigma_perp_cm == pytest.approx(6.5)
    assert point.geometry_band_2sigma_cm == pytest.approx(13.0)
    json.dumps(asdict(region), allow_nan=False)
    assert all(type(value) is float for value in region.image_region_px + region.court_bounds_m)
    assert type(region.geometry_sigma_bound_cm) is float
    assert type(region.geometry_band_cm) is float


@pytest.mark.parametrize(("region", "bounds"), [
    ((250, 200, 250, 200), (2.5, 2.5, 4.0, 4.0)),
    ((250, 100, 250, 400), (2.5, 2.5, 2.0, 8.0)),
    ((100, 200, 250, 200), (1.0, 2.5, 4.0, 4.0)),
])
def test_zero_area_regions_are_valid_closed_bounds(tmp_path, region, bounds):
    path, _ = _calibration(tmp_path)
    projection = _context(path).project_region(region)
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx(bounds)
    assert projection.geometry_sigma_bound_cm == 13.0
    assert projection.geometry_band_cm == 26.0


def test_bound_covers_interior_control_nodes_not_just_projected_corners(tmp_path):
    total = np.ones((7, 7))
    total[2, 1] = 98.0
    total[6, 6] = 999.0  # Outside all cells touched by this region.
    path, _ = _calibration(tmp_path, h=np.diag([0.01, 0.01, 1.0]),
                           xs=np.arange(7), ys=np.arange(7), total=total, perp=np.zeros((7, 7)))
    projection = _context(path).project_region((50, 50, 250, 250))
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx((0.5, 2.5, 0.5, 2.5))
    assert projection.geometry_sigma_bound_cm == 98.0
    assert projection.geometry_band_cm == 196.0


def test_closed_gridline_point_includes_all_touching_cells(tmp_path):
    path, _ = _calibration(tmp_path)
    projection = _context(path).project_region((500, 500, 500, 500))
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx((5.0, 5.0, 10.0, 10.0))
    assert projection.geometry_sigma_bound_cm == 23.0


def test_grid_outer_boundaries_are_inclusive(tmp_path):
    path, _ = _calibration(tmp_path, h=np.diag([0.1, 0.1, 1.0]))
    projection = _context(path).project_region((0, 0, 100, 200))
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx((0.0, 10.0, 0.0, 20.0))
    assert projection.geometry_sigma_bound_cm == 23.0


def test_image_outer_pixel_centers_are_inclusive(tmp_path):
    path, _ = _calibration(tmp_path)
    projection = _context(path).project_region((0, 0, 999, 999))
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx((0.0, 9.99, 0.0, 19.98))


@pytest.mark.parametrize("region", [
    (-1e-12, 0, 10, 10), (0, -1e-12, 10, 10),
    (0, 0, 1000, 10), (0, 0, 10, 1000),
])
def test_any_part_outside_image_is_unknown_not_clamped(tmp_path, region):
    path, _ = _calibration(tmp_path)
    projection = _context(path).project_region(region)
    _assert_unknown(projection, "image pixel bounds")
    assert projection.image_region_px == region


@pytest.mark.parametrize("region", [
    (0, 0, 100.000001, 200), (0, 0, 100, 200.000001),
])
def test_any_part_outside_grid_is_unknown_not_clamped(tmp_path, region):
    path, _ = _calibration(tmp_path, h=np.diag([0.1, 0.1, 1.0]))
    _assert_unknown(_context(path).project_region(region), "grid coverage")


def test_grid_lower_bound_is_not_clamped(tmp_path):
    h = np.array([[0.01, 0, -1.0], [0, 0.02, 0], [0, 0, 1.0]])
    path, _ = _calibration(tmp_path, h=h)
    _assert_unknown(_context(path).project_region((99, 100, 200, 200)), "grid coverage")


def test_unready_and_missing_map_calibrations_abstain(tmp_path):
    missing = _context(None).project_region((0, 0, 1, 1))
    _assert_unknown(missing, "missing calibration")
    assert missing.image_region_px == (0.0, 0.0, 1.0, 1.0)
    path, map_path = _calibration(tmp_path)
    map_path.unlink()
    _assert_unknown(_context(path).project_region((0, 0, 1, 1)), "unusable calibration")


def test_nonfinite_map_is_unusable_not_zero_geometry(tmp_path):
    total = np.ones((3, 3))
    total[1, 1] = np.nan
    path, _ = _calibration(tmp_path, total=total)
    _assert_unknown(_context(path).project_region((100, 100, 250, 200)), "unusable calibration")


def test_projection_reuses_the_loaded_map_after_sidecar_disappears(tmp_path):
    path, map_path = _calibration(tmp_path)
    court = _context(path)
    map_path.unlink()
    path.unlink()
    projection = court.project_region((100, 100, 250, 200))
    assert projection.status == "projected"
    assert projection.geometry_sigma_bound_cm == 13.0


def test_projective_rectangle_bounds_use_all_four_corners(tmp_path):
    h = np.array([[0.01, 0.002, 0.1], [0.001, 0.02, 0.2], [0.001, 0.0005, 1.0]])
    path, _ = _calibration(tmp_path, h=h)
    projection = _context(path).project_region((100, 100, 300, 400))
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx((1.3 / 1.15, 3.9 / 1.5, 2.5 / 1.35, 8.3 / 1.3))
    assert projection.geometry_sigma_bound_cm == 13.0


@pytest.mark.parametrize("region", [
    (400, 100, 600, 200),  # Finite corner denominators with opposite signs.
    (400, 100, 500, 200),  # A corner lies on the horizon.
    (500 - 1e-10, 100, 500 - 1e-10, 200),  # Cancellation near the horizon.
])
@pytest.mark.parametrize("scale", [1.0, -1e120, 1e-250])
def test_horizon_crossing_or_near_horizon_regions_abstain(tmp_path, region, scale):
    h = np.array([[0.01, 0, 0], [0, 0.02, 0], [0.001, 0, -0.5]])
    path, _ = _calibration(tmp_path, h=h, h_scale=scale)
    court = _context(path)
    assert court.ready
    _assert_unknown(court.project_region(region), "horizon")


@pytest.mark.parametrize("scale", [1.0, -1.0, 1e-300, -1e-300, 1e300, -1e300])
def test_extreme_homogeneous_scales_preserve_region_and_uncertainty(tmp_path, scale):
    path, _ = _calibration(tmp_path, h_scale=scale, inverse_scale=-3e80)
    court = _context(path)
    assert court.ready
    projection = court.project_region(np.array([100, 100, 250, 200], dtype=np.int64))
    assert projection.status == "projected"
    assert projection.court_bounds_m == pytest.approx((1.0, 2.5, 2.0, 4.0))
    assert projection.geometry_sigma_bound_cm == 13.0
    json.dumps(asdict(projection), allow_nan=False)


def test_nonfinite_projected_coordinates_abstain(tmp_path):
    path, _ = _calibration(tmp_path, h=np.diag([1.0, 1.0, 1e-307]))
    court = _context(path)
    assert court.ready
    _assert_unknown(court.project_region((100, 100, 200, 200)), "projection is not finite")


def test_total_smaller_than_perpendicular_abstains_without_substitution(tmp_path):
    path, _ = _calibration(tmp_path, total=np.full((3, 3), 1.0), perp=np.full((3, 3), 2.0))
    court = _context(path)
    assert court.ready
    _assert_unknown(court.project_region((100, 100, 250, 200)), "smaller than perpendicular")
    # Region-only consistency checking must not change legacy point output.
    assert court.project((250, 200)).geometry_sigma_perp_cm == 2.0


def test_total_perpendicular_roundoff_is_tolerated(tmp_path):
    path, _ = _calibration(tmp_path, total=np.full((3, 3), 2.0),
                           perp=np.full((3, 3), 2.0 + 1e-13))
    projection = _context(path).project_region((100, 100, 250, 200))
    assert projection.status == "projected"
    assert projection.geometry_sigma_bound_cm == 2.0


def test_inconsistent_nodes_outside_selected_cells_do_not_invalidate_region(tmp_path):
    total, perp = np.ones((5, 5)), np.zeros((5, 5))
    perp[4, 4] = 2.0
    path, _ = _calibration(tmp_path, h=np.eye(3), xs=np.arange(5), ys=np.arange(5),
                           total=total, perp=perp)
    projection = _context(path).project_region((0.25, 0.25, 0.75, 0.75))
    assert projection.status == "projected"
    assert projection.geometry_sigma_bound_cm == 1.0


def test_zero_geometry_map_has_exact_zero_band(tmp_path):
    path, _ = _calibration(tmp_path, total=np.zeros((3, 3)), perp=np.zeros((3, 3)))
    projection = _context(path).project_region((100, 100, 250, 200), k_sigma=1e300)
    assert projection.status == "projected"
    assert projection.geometry_sigma_bound_cm == 0.0
    assert projection.geometry_band_cm == 0.0


def test_geometry_band_overflow_abstains(tmp_path):
    path, _ = _calibration(tmp_path)
    _assert_unknown(_context(path).project_region((100, 100, 250, 200), k_sigma=1e308),
                    "geometry uncertainty")


@pytest.mark.parametrize("region", [
    None, "0,0,1,1", [], [0, 0, 1], [0, 0, 1, 1, 2],
    [True, 0, 1, 1], [0, np.bool_(False), 1, 1], [False] * 4,
    ["0", "0", "1", "1"], [0, 0, np.nan, 1], [0, -np.inf, 1, 1],
    [0, 0, 1, np.inf], [2, 0, 1, 1], [0, 2, 1, 1],
    [[0, 0], [1, 1]], [0j, 0, 1, 1], [0, 0, 1 << 1200, 1],
])
def test_invalid_regions_raise_even_without_calibration(region):
    with pytest.raises(ValueError):
        _context(None).project_region(region)


@pytest.mark.parametrize("k_sigma", [
    0, -1, np.nan, np.inf, -np.inf, True, np.bool_(True), "2", None, [2], 2j,
])
def test_invalid_sigma_multipliers_raise_even_without_calibration(k_sigma):
    with pytest.raises(ValueError):
        _context(None).project_region((0, 0, 1, 1), k_sigma=k_sigma)
