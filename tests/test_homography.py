import cv2
import numpy as np
import pytest

from level1.court_model import KEYPOINTS
from level1.homography import (DegenerateConfigurationError, apply_homography, dlt_homography,
                               hartley_normalize, invert_homography, reprojection_errors)


# Returns a random broadcast like court to image homography with a foreshortened far court
def random_broadcast_H(rng: np.random.Generator) -> np.ndarray:
    src = np.array([[0, 0], [10.97, 0], [0, 23.77], [10.97, 23.77]])
    far_y, near_y = rng.uniform(120, 260), rng.uniform(560, 700)
    far_l, far_r = rng.uniform(380, 480), rng.uniform(800, 900)
    near_l, near_r = rng.uniform(60, 250), rng.uniform(1030, 1220)
    dst = np.array([[far_l, far_y], [far_r, far_y + rng.normal(0, 5)], [near_l, near_y],
                    [near_r, near_y + rng.normal(0, 5)]])
    H, _ = cv2.findHomography(src, dst, 0)
    return H


# Returns the relative Frobenius difference between two homographies after scaling both to a last entry of 1
def rel_err(A, B):
    A, B = A / A[2, 2], B / B[2, 2]
    return np.linalg.norm(A - B) / np.linalg.norm(B)


# Normalized points have zero centroid and mean distance root 2 and T reproduces them
def test_hartley_normalization():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1000, (30, 2))
    pn, T = hartley_normalize(p)
    assert np.allclose(pn.mean(axis=0), 0, atol=1e-12)
    assert np.linalg.norm(pn, axis=1).mean() == pytest.approx(np.sqrt(2))
    assert np.allclose(apply_homography(T, p), pn)


# Matches OpenCV findHomography with method 0 to 1e-6 relative error on exact synthetic data
@pytest.mark.parametrize("seed", range(20))
def test_matches_opencv_exact(seed):
    rng = np.random.default_rng(seed)
    H_true = random_broadcast_H(rng)
    src = np.vstack([KEYPOINTS, rng.uniform([0, 0], [10.97, 23.77], (10, 2))])
    dst = apply_homography(H_true, src)
    H_ours = dlt_homography(src, dst)
    H_cv, _ = cv2.findHomography(src, dst, 0)
    assert H_ours[2, 2] == 1.0
    assert rel_err(H_ours, H_cv) < 1e-6
    assert rel_err(H_ours, H_true) < 1e-6


# Four exact correspondences recover H exactly
def test_four_points_exact():
    rng = np.random.default_rng(1)
    H_true = random_broadcast_H(rng)
    src = KEYPOINTS[:4]
    H = dlt_homography(src, apply_homography(H_true, src))
    assert rel_err(H, H_true) < 1e-9


# With 1 px noise our least squares fit and OpenCV's agree to well below the noise level
def test_noisy_least_squares_close_to_opencv():
    rng = np.random.default_rng(2)
    H_true = random_broadcast_H(rng)
    dst = apply_homography(H_true, KEYPOINTS) + rng.normal(0, 1.0, KEYPOINTS.shape)
    H_ours = dlt_homography(KEYPOINTS, dst)
    H_cv, _ = cv2.findHomography(KEYPOINTS, dst, 0)
    grid = np.stack(np.meshgrid(np.linspace(0, 10.97, 5), np.linspace(0, 23.77, 9)), -1).reshape(-1, 2)
    diff = np.linalg.norm(apply_homography(H_ours, grid) - apply_homography(H_cv, grid), axis=1)
    assert diff.max() < 0.3
    assert reprojection_errors(H_ours, KEYPOINTS, dst).mean() < 2.0


# Hartley normalization gives errors no worse than the unnormalized DLT on noisy image points
def test_normalization_improves_conditioning():
    rng = np.random.default_rng(3)
    errs_n, errs_u = [], []
    for _ in range(50):
        H_true = random_broadcast_H(rng)
        img = apply_homography(H_true, KEYPOINTS)
        noisy = img + rng.normal(0, 1.0, img.shape)
        for norm, errs in ((True, errs_n), (False, errs_u)):
            H = dlt_homography(noisy, KEYPOINTS, normalize=norm)
            errs.append(np.abs(apply_homography(H, img) - KEYPOINTS).mean())
    assert np.mean(errs_n) <= np.mean(errs_u) * 1.01


# The inverse homography maps projected points back to the originals
def test_inverse_roundtrip():
    rng = np.random.default_rng(4)
    H = random_broadcast_H(rng)
    Hi = invert_homography(H)
    assert Hi[2, 2] == pytest.approx(1.0)
    assert np.allclose(apply_homography(Hi, apply_homography(H, KEYPOINTS)), KEYPOINTS, atol=1e-9)


# Too few points and collinear points and mismatched shapes and NaNs are rejected
def test_degenerate_inputs():
    with pytest.raises(DegenerateConfigurationError):
        dlt_homography(KEYPOINTS[:3], KEYPOINTS[:3])
    collinear = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], float)
    with pytest.raises(DegenerateConfigurationError):
        dlt_homography(collinear, collinear)
    with pytest.raises(ValueError):
        dlt_homography(KEYPOINTS, KEYPOINTS[:5])
    bad = KEYPOINTS.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        dlt_homography(bad, KEYPOINTS)
