import cv2
import numpy as np
import pytest

from level1 import synth
from level1.config import load_config
from level1.court_model import KEYPOINTS, CourtModel
from level1.keypoints import Keypoint
from level1.homography import apply_homography, dlt_homography, dlt_homography_batch, invert_homography
from level1.model_fit import (associate, fit_model, plausible, quad_convex, quad_signed_area, ransac_homography,
                              raster_counts)
from level1.manual_h import compute_manual_H
from level1.rectify import rect_geometry, rectify
from level1.run import process_image, run_front_end


# Shared config for the model fitting tests
@pytest.fixture(scope="module")
def cfg():
    return load_config()


# Two synthetic scenes shared by the end to end fitting tests
@pytest.fixture(scope="module")
def scenes(cfg):
    return [synth.generate_scene(s, cfg) for s in (51, 52)]


# The batched DLT gives the same homographies as the single DLT and marks degenerate sets as NaN
def test_batch_dlt_matches_single():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 20, (50, 4, 2))
    dst = rng.uniform(0, 1000, (50, 4, 2))
    Hb = dlt_homography_batch(src, dst)
    for s, d, h in zip(src, dst, Hb):
        assert np.allclose(h, dlt_homography(s, d), rtol=1e-9, atol=1e-9)
    bad = np.array([[[0, 0], [1, 1], [2, 2], [3, 3]]], float)
    assert np.isnan(dlt_homography_batch(bad, bad)).all()


# Quad helpers report orientation and convexity
def test_quad_helpers():
    sq = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], float)
    bow = np.array([[[0, 0], [1, 1], [1, 0], [0, 1]]], float)
    assert quad_signed_area(sq)[0] == pytest.approx(1.0)
    assert quad_convex(sq)[0] and not quad_convex(bow)[0]


# Plausibility keeps a real broadcast homography and rejects an upside down one and a tiny one
def test_plausible(cfg, scenes):
    W, H = cfg["image_size"]
    Ht = np.asarray(scenes[0].gt["H_court2img"])
    flip = Ht @ np.array([[1, 0, 0], [0, -1, 23.77], [0, 0, 1]])
    tiny = np.array([[0.01, 0, 1], [0, 0.01, 1], [0, 0, 1]]) @ Ht
    assert plausible(np.stack([Ht, flip, tiny]), W, H, cfg).tolist() == [True, False, False]


# RANSAC drops a gross outlier and recovers the homography from the rest
def test_ransac_rejects_outlier(scenes):
    Ht = np.asarray(scenes[0].gt["H_court2img"])
    xy = CourtModel().centerline_keypoints()
    uv = apply_homography(Ht, xy)
    uv[3] += [40.0, -25.0]
    H, inl = ransac_homography(xy, uv, list(range(1, 15)), 2.0, 300, np.random.default_rng(0))
    assert 4 not in inl and len(inl) == 13
    assert np.abs(apply_homography(H, xy) - apply_homography(Ht, xy)).max() < 1e-6


# Association pairs each projected keypoint with the nearest candidate only once
def test_associate(scenes):
    Ht = np.asarray(scenes[0].gt["H_court2img"])
    xy = CourtModel().centerline_keypoints()
    uv = apply_homography(Ht, xy)
    cands = [Keypoint(p + 0.5, p, 0, 0, 10, 0.0, False) for p in uv[:6]]
    a = associate(Ht, xy, cands, 3.0)
    assert sorted(a) == [1, 2, 3, 4, 5, 6]


# The automatic fit on synthetic scenes lands within a few centimeters of the truth along the boundary lines
def test_fit_on_synthetic(cfg, scenes):
    for sc in scenes:
        fe = run_front_end(sc.frames[0], cfg)
        fr = fit_model(fe.lines, fe.keypoints, fe.mask.mask, cfg)
        assert fr.status == "ok"
        err = synth.boundary_error_cm(fr.H_img2court, np.asarray(sc.gt["H_court2img"]))
        assert err["mean"] < 3.0
        assert len(fr.inlier_ids) >= 6 and fr.reproj_rms_px < 2.0


# A blank image fails and the manual homography is used as the fallback with the right status
def test_fallback_to_manual(cfg, scenes):
    blank = np.full((720, 1280, 3), (60, 120, 60), np.uint8)
    assert process_image(blank, "blank", cfg).result.status == "auto_failed"
    Ht = np.asarray(scenes[0].gt["H_court2img"])
    pts = {k: tuple(p) for k, p in zip(range(1, 5), apply_homography(Ht, KEYPOINTS[:4]))}
    run = process_image(blank, "blank", cfg, manual=compute_manual_H(pts))
    assert run.result.source == "manual" and run.result.status == "auto_failed"
    assert np.allclose(run.result.H_img2court, run.result.H_img2court_manual)
    assert run.rectified is not None


# The rectified image has the expected size and the painted lines land on the model lines
def test_rectify(cfg, scenes):
    T, (w, h) = rect_geometry(cfg)
    assert (w, h) == (649, 1289)
    sc = scenes[0]
    H_i2c = invert_homography(np.asarray(sc.gt["H_court2img"]))
    rect = rectify(sc.reference, H_i2c, cfg, draw_model=False)
    assert rect.shape[:2] == (h, w)
    gray = rect.mean(axis=2)
    model = CourtModel.from_config(cfg)
    lines = model.model_mask(50.0, 1.0)[:h, :w] > 0
    rows = np.zeros_like(lines)
    rows[int(T[1, 2]) + 200: int(T[1, 2] + 23.77 * 50) - 200] = True
    on = gray[lines & rows].mean()
    near = gray[cv2.dilate(lines.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~lines & rows].mean()
    assert on > near + 30


# The fitted model covers mostly painted pixels for a good fit
def test_raster_counts(cfg, scenes):
    sc = scenes[1]
    fe = run_front_end(sc.reference, cfg)
    hits, misses = raster_counts(np.asarray(sc.gt["H_court2img"]), fe.mask.mask, CourtModel.from_config(cfg))
    assert hits / (hits + misses) > 0.5
