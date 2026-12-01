import numpy as np
import pytest

from level1 import synth
from level1.api import load_level1, position_sigma_cm
from level1.config import load_config
from level1.court_model import CourtModel
from level1.run import process_image
from level1.uncertainty import UncertaintyMap, compute_uncertainty, nearest_boundary_normal, sigma_px_auto


# Shared config for the uncertainty tests
@pytest.fixture(scope="module")
def cfg():
    return load_config()


# One synthetic scene with its true homography and the fourteen centerline keypoints
@pytest.fixture(scope="module")
def scene(cfg):
    sc = synth.generate_scene(51, cfg)
    return sc, np.asarray(sc.gt["H_court2img"]), CourtModel.from_config(cfg).centerline_keypoints()


# Zero pixel noise gives zero spread everywhere
def test_zero_noise_zero_spread(cfg, scene):
    _, H, xy = scene
    u = compute_uncertainty(H, xy, 0.0, cfg)
    assert u.total_cm.max() < 1e-6 and u.boundary_perp_cm.max() < 1e-6


# The spread grows linearly with the pixel noise and is larger at the far baseline than the near one
def test_spread_scales_and_grows_with_distance(cfg, scene):
    _, H, xy = scene
    u1 = compute_uncertainty(H, xy, 1.0, cfg)
    u2 = compute_uncertainty(H, xy, 2.0, cfg)
    assert u2.boundary_total_cm.mean() / u1.boundary_total_cm.mean() == pytest.approx(2.0, rel=0.1)
    s = u1.summary()
    assert s["far_baseline"]["perp_mean"] > 1.5 * s["near_baseline"]["perp_mean"]
    assert all(v["perp_mean"] <= v["mean"] + 1e-9 for v in s.values())


# Fewer fitting keypoints give a larger spread than all fourteen
def test_fewer_points_more_spread(cfg, scene):
    _, H, xy = scene
    corners = compute_uncertainty(H, xy[:4], 1.0, cfg).boundary_total_cm.mean()
    full = compute_uncertainty(H, xy, 1.0, cfg).boundary_total_cm.mean()
    assert corners > full


# Grid points take the normal of the nearest boundary line
def test_nearest_boundary_normal():
    n = nearest_boundary_normal(np.array([[5.0, 0.3], [1.5, 12.0], [9.5, 12.0], [5.0, 23.5]]))
    assert np.allclose(np.abs(n), [[0, 1], [1, 0], [1, 0], [0, 1]])


# Interpolation returns the grid values at grid nodes and the map survives a save and load
def test_interpolation_and_roundtrip(cfg, scene, tmp_path):
    _, H, xy = scene
    u = compute_uncertainty(H, xy, 1.0, cfg)
    pts = np.array([[u.xs[3], u.ys[5]], [u.xs[10], u.ys[30]]])
    assert np.allclose(u.position_sigma(pts), [u.perp_cm[5, 3], u.perp_cm[30, 10]])
    v = UncertaintyMap.load(u.save(tmp_path / "m.npz"))
    assert np.allclose(v.perp_cm, u.perp_cm) and v.summary() == u.summary()


# The residual based pixel noise applies the parameter correction and the floor and the fallback
def test_sigma_px_auto(cfg):
    assert sigma_px_auto(1.0, 12, cfg) == pytest.approx(np.sqrt(24 / 16))
    assert sigma_px_auto(0.1, 12, cfg) == 0.5
    assert sigma_px_auto(None, 4, cfg) == 1.5


# The team API reads the uncertainty map next to a saved result
def test_api_position_sigma(cfg, scene, tmp_path):
    from level1.run import save_outputs
    sc, _, _ = scene
    run = process_image(sc.reference, "synth51", cfg)
    save_outputs(run, tmp_path)
    r = load_level1(tmp_path / "synth51.json")
    s = position_sigma_cm(np.array([[1.37, 0.0], [1.37, 23.77]]), r)
    assert s.shape == (2,) and np.all(s > 0) and s[0] > s[1]
    assert r.uncertainty["boundary_sigma_cm"]["far_baseline"]["perp_mean"] > 0
