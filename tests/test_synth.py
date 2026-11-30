import numpy as np
import pytest

from level1 import synth
from level1.config import get, load_config
from level1.court_model import KEYPOINTS
from level1.homography import apply_homography, invert_homography


# Shared config for the synthetic scene tests
@pytest.fixture(scope="module")
def cfg():
    return load_config()


# A few generated single frame scenes reused across tests
@pytest.fixture(scope="module")
def scenes(cfg):
    return [synth.generate_scene(seed, cfg) for seed in (11, 12, 13)]


# Sampled cameras respect the height and distance and pitch ranges and keep all keypoints in view
def test_camera_ranges(cfg):
    s = get(cfg, "synth")
    W, H = get(cfg, "image_size")
    for seed in range(25):
        cam = synth.sample_camera(np.random.default_rng(seed), cfg)
        assert s["cam_height_m"][0] <= cam.height_m <= s["cam_height_m"][1]
        behind = cam.center[1] - 23.77
        assert s["cam_behind_m"][0] <= behind <= s["cam_behind_m"][1]
        assert s["pitch_deg"][0] <= cam.pitch_deg <= s["pitch_deg"][1]
        uv = apply_homography(cam.H_court2img, KEYPOINTS)
        m = s["margin_px"]
        assert np.all((uv[:, 0] >= m - 1e-6) & (uv[:, 0] <= W - m + 1e-6))
        assert np.all((uv[:, 1] >= m - 1e-6) & (uv[:, 1] <= H - m + 1e-6))


# The camera rotation is orthonormal and the ground homography agrees with full 3D projection
def test_camera_geometry(cfg):
    cam = synth.sample_camera(np.random.default_rng(3), cfg)
    assert np.allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(cam.R) == pytest.approx(1.0)
    uv3d, depth = cam.project(np.c_[KEYPOINTS, np.zeros(14)])
    assert np.all(depth > 0)
    assert np.allclose(uv3d, apply_homography(cam.H_court2img, KEYPOINTS), atol=1e-9)


# The far baseline appears above the near one and left stays left and a raised point appears higher
def test_broadcast_orientation(cfg):
    cam = synth.sample_camera(np.random.default_rng(5), cfg)
    uv = apply_homography(cam.H_court2img, KEYPOINTS)
    assert uv[0, 1] < uv[2, 1] and uv[1, 1] < uv[3, 1]
    assert uv[0, 0] < uv[1, 0] and uv[2, 0] < uv[3, 0]
    ground, _ = cam.project(np.array([[5.0, 20.0, 0.0]]))
    raised, _ = cam.project(np.array([[5.0, 20.0, -1.0]]))
    assert raised[0, 1] < ground[0, 1]


# The same seed reproduces identical frames and a different seed does not
def test_determinism(cfg, scenes):
    again = synth.generate_scene(11, cfg)
    assert np.array_equal(again.frames[0], scenes[0].frames[0])
    assert not np.array_equal(scenes[0].frames[0], scenes[1].frames[0])


# Painted lines in the clean reference stand out from nearby court by the amount their projected thickness predicts
def test_lines_rendered_where_homography_says(scenes):
    for sc in scenes:
        H = np.asarray(sc.gt["H_court2img"])
        gray = sc.reference.mean(axis=2)
        xs = np.linspace(2.0, 9.0, 30)

        # Samples the gray level at court points through the true homography with bilinear interpolation
        def sample(pts):
            uv = apply_homography(H, pts)
            u0, v0 = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            a, b = uv[:, 0] - u0, uv[:, 1] - v0
            return ((1 - a) * (1 - b) * gray[v0, u0] + a * (1 - b) * gray[v0, u0 + 1]
                    + (1 - a) * b * gray[v0 + 1, u0] + a * b * gray[v0 + 1, u0 + 1])

        near_line = sample(np.c_[xs, np.full(30, 23.77 - 0.025)]).mean()
        near_court = sample(np.c_[xs, np.full(30, 23.27)]).mean()
        assert near_line > near_court + 40
        xs = np.linspace(2.0, 5.0, 30)
        far_line = sample(np.c_[xs, np.full(30, 5.485 + 0.025)]).mean()
        far_court = sample(np.c_[xs, np.full(30, 6.2)]).mean()
        edge = apply_homography(H, np.array([[3.5, 5.485], [3.5, 5.535]]))
        thick_px = edge[1, 1] - edge[0, 1]
        sigma = np.hypot(sc.look["blur_sigma"], 0.5)
        step = np.mean(sc.look["line_bgr"]) - np.mean(sc.look["court_bgr"])
        expected = thick_px * step / (np.sqrt(2 * np.pi) * sigma)
        assert far_line - far_court > 0.5 * expected


# Ground truth holds both homography directions as inverses and keypoints that match them
def test_ground_truth_consistent(scenes):
    gt = scenes[0].gt
    H_c2i, H_i2c = np.asarray(gt["H_court2img"]), np.asarray(gt["H_img2court"])
    assert np.allclose(H_c2i @ H_i2c / (H_c2i @ H_i2c)[2, 2], np.eye(3), atol=1e-9)
    kps = np.array([gt["keypoints_px"][str(i)] for i in range(1, 15)])
    assert np.allclose(apply_homography(H_c2i, KEYPOINTS), kps)
    assert synth.keypoint_error_px(H_c2i, gt).max() < 1e-9


# Boundary error is zero for the true homography and matches a known 1 cm shift
def test_boundary_error(scenes):
    H_c2i = np.asarray(scenes[0].gt["H_court2img"])
    H_i2c = invert_homography(H_c2i)
    exact = synth.boundary_error_cm(H_i2c, H_c2i)
    assert exact["max"] < 1e-6
    shift = np.array([[1.0, 0.0, 0.01], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    e = synth.boundary_error_cm(shift @ H_i2c, H_c2i)
    assert e["mean"] == pytest.approx(1.0, abs=1e-6)
    assert e["left_singles"]["perp_mean"] == pytest.approx(1.0, abs=1e-6)
    assert e["far_baseline"]["perp_mean"] == pytest.approx(0.0, abs=1e-6)


# Saved scenes use the clip folder layout with a reference image and ground truth JSON
def test_save_scene(tmp_path, scenes):
    d = synth.save_scene(scenes[0], tmp_path)
    assert (d / "0000.png").exists() and (d / "reference.png").exists() and (d / "gt.json").exists()
