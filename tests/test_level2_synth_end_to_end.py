import numpy as np
import pytest

from level2.config import load_config, load_level1_config
from level2.court_prior import prior_from_result
from level2.detect import BallDetector, frames_from_list
from level2.evaluate import evaluate_track
from level2.synth import generate_ball_scene
from level2.tracker import track_candidates


@pytest.fixture(scope="module")
def scene_and_cfg():
    cfg = load_config()
    cfg["synth"]["n_frames"] = 45
    return generate_ball_scene(7, cfg, load_level1_config()), cfg


def test_roi_contains_ball_and_size_prior_matches_camera(scene_and_cfg):
    sc, cfg = scene_and_cfg
    prior = prior_from_result(sc.level1_result(), cfg)
    vis = sc.labels[sc.labels["visibility"] > 0]
    assert all(prior.roi_mask[int(y), int(x)] for x, y in vis[["x", "y"]].to_numpy())
    # a ball resting on the court at these points has a known diameter from the true camera
    xy = np.array([[3.0, 20.0], [5.5, 12.0], [8.0, 3.0]])
    uv, depth = sc.camera.project(np.c_[xy, np.zeros(3)])
    true_d = sc.camera.f_px * 0.067 / depth
    est = prior.expected_diameter_px(uv)
    np.testing.assert_allclose(est, true_d, rtol=0.1)


@pytest.mark.parametrize("use_prior", [False, True])
def test_detect_and_track(scene_and_cfg, use_prior):
    sc, cfg = scene_and_cfg
    prior = prior_from_result(sc.level1_result(), cfg) if use_prior else None
    cands = BallDetector(cfg, prior).detect_clip(frames_from_list(sc.frames))
    r = evaluate_track(track_candidates(cands, sc.scene_id, cfg), sc.labels, 5.0)
    assert r["f1"] > 0.8, r
