import numpy as np

from level1.config import load_config
from level1.homography import apply_homography, invert_homography
from level1.parallax import ball_height_shift, boundary_shift_cm, focal_candidates
from level1.synth import sample_camera
from level1.uncertainty import boundary_samples


# Draws a few synthetic broadcast cameras with known pose
def cameras(n=5, seed=0):
    cfg = load_config()
    rng = np.random.default_rng(seed)
    return cfg, [sample_camera(rng, cfg) for _ in range(n)]


# The shift estimated from H alone matches projecting a raised ball center through the ground plane H
def test_center_shift_matches_exact_projection():
    _, cams = cameras()
    pts, _, _ = boundary_samples(0.5)
    for cam in cams:
        uv, _ = cam.project(np.c_[pts, np.full(len(pts), -0.033)])
        true = apply_homography(invert_homography(cam.H_court2img), uv) - pts
        est = ball_height_shift(cam.H_court2img, pts)["center_m"]
        assert np.abs(est - true).max() < 0.005


# The ball center lands beyond the far baseline more than beyond the near one and the blob bottom is much closer
def test_far_shift_larger_and_bottom_small():
    _, cams = cameras(3)
    for cam in cams:
        b = boundary_shift_cm(cam.H_court2img)
        assert b["far_baseline"]["center_perp_mean"] > b["near_baseline"]["center_perp_mean"] > 3.0
        assert b["far_baseline"]["bottom_perp_mean"] < 1.0


# Both focal constraints recover the true focal length from an exact homography
def test_focal_candidates_exact():
    cfg, cams = cameras(3)
    for cam in cams:
        f_orth, f_eq = focal_candidates(cam.H_court2img, tuple(cfg["image_size"]))
        assert abs(f_orth / cam.f_px - 1) < 1e-6
        assert abs(f_eq / cam.f_px - 1) < 1e-6
