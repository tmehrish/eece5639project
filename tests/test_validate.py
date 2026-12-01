import numpy as np
import pytest

from level1 import synth
from level1.config import load_config
from level1.court_model import KEYPOINTS, CourtModel
from level1.homography import apply_homography, invert_homography
from level1.run import process_image, run_front_end
from level1.validate import (aspect_error_pct, boundary_error_cm, keypoint_errors, parallelism_deg, passes_gates,
                             vs_manual_cm)


# Shared config for the validation tests
@pytest.fixture(scope="module")
def cfg():
    return load_config()


# One synthetic scene with its true homography in both directions
@pytest.fixture(scope="module")
def scene(cfg):
    sc = synth.generate_scene(52, cfg)
    H = np.asarray(sc.gt["H_court2img"])
    return sc, H, invert_homography(H)


# Identical homographies agree exactly and a 10 cm court shift shows up as 10 cm
def test_vs_manual(cfg, scene):
    _, H, Hi = scene
    same = vs_manual_cm(Hi, H, cfg)
    assert same["max"] < 1e-6 and max(same["per_line"].values()) < 1e-6
    shift = np.array([[1, 0, 0.1], [0, 1, 0], [0, 0, 1]]) @ Hi
    d = vs_manual_cm(shift, H, cfg)
    assert d["mean"] == pytest.approx(10.0, abs=1e-6)
    assert boundary_error_cm(shift, H)["left_singles"]["perp_mean"] == pytest.approx(10.0, abs=1e-6)


# Detected lines mapped through the true homography are parallel and a tilted homography is caught
def test_parallelism(cfg, scene):
    sc, H, Hi = scene
    fe = run_front_end(sc.reference, cfg)
    model = CourtModel.from_config(cfg)
    p = parallelism_deg(fe.lines, Hi, model, cfg)
    assert p["baselines"] is not None and p["sidelines"] is not None
    assert max(p.values()) < 0.3
    tilt = np.array([[1, 0, 0], [0, 1, 0], [0.001, 0, 1]]) @ Hi
    q = parallelism_deg(fe.lines, tilt, model, cfg)
    assert q["baselines"] > 1.0 and q["sidelines"] < 0.3


# Aspect error is zero for exact keypoints and picks up a stretched homography
def test_aspect(scene):
    _, H, Hi = scene
    xy = CourtModel().centerline_keypoints()
    kps = {k: tuple(p) for k, p in zip(range(1, 15), apply_homography(H, xy))}
    assert aspect_error_pct(kps, Hi, xy) < 1e-6
    stretch = np.diag([1.0, 1.05, 1.0]) @ Hi
    assert aspect_error_pct(kps, stretch, xy) == pytest.approx(5.0, abs=1e-6)
    assert aspect_error_pct({k: kps[k] for k in (1, 2, 3)}, Hi, xy) is None


# Keypoint errors skip labels outside the image
def test_keypoint_errors(scene):
    _, H, _ = scene
    lab = apply_homography(H, KEYPOINTS) + [3.0, 4.0]
    lab[0] = [-5.0, 10.0]
    e = keypoint_errors(H, lab, KEYPOINTS, (1280, 720))
    assert np.isnan(e[0]) and np.allclose(e[1:], 5.0)


# Gates fail on large RMS or parallelism or aspect and skip missing metrics
def test_gates(cfg):
    ok = {"reproj_rms_px": 1.0, "parallelism_deg": {"baselines": 0.2, "sidelines": None}, "aspect_error_pct": None}
    assert passes_gates(ok, cfg)
    assert not passes_gates({**ok, "reproj_rms_px": 12.0}, cfg)
    assert not passes_gates({**ok, "parallelism_deg": {"baselines": 1.5, "sidelines": 0.1}}, cfg)
    assert not passes_gates({**ok, "aspect_error_pct": 3.0}, cfg)


# The pipeline fills every validation field on a synthetic scene
def test_pipeline_validation(cfg, scene):
    sc, _, _ = scene
    v = process_image(sc.reference, "synth52", cfg).result.validation
    assert v["reproj_rms_px"] < 2.0 and v["aspect_error_pct"] < 1.0
    assert max(a for a in v["parallelism_deg"].values() if a is not None) < 0.5
    assert passes_gates(v, cfg)
