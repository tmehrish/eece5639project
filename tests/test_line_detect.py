import cv2
import numpy as np
import pytest

from level1.config import load_config
from level1.keypoints import candidate_keypoints, intersect
from level1.line_detect import (Line, check_vanishing_point, detect_lines, fit_line_tls, line_angle_deg,
                                merge_segments, segments_to_theta_rho, vanishing_point)


# Renders anti aliased lines with known sub pixel positions into a binary mask by thresholding coverage
def render_mask(lines_px, shape=(400, 600), width=3.0, ss=8):
    big = np.zeros((shape[0] * ss, shape[1] * ss), np.uint8)
    for p0, p1 in lines_px:
        a = (np.asarray(p0) + 0.5) * ss - 0.5
        b = (np.asarray(p1) + 0.5) * ss - 0.5
        cv2.line(big, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 255, int(round(width * ss)))
    small = cv2.resize(big, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return np.where(small >= 128, 255, 0).astype(np.uint8)


# Returns the line through two points in normalized a b c form
def true_line(p0, p1):
    l = np.cross([*p0, 1.0], [*p1, 1.0])
    return l / np.hypot(l[0], l[1])


# The total least squares fit recovers a known line exactly from noise free points
def test_fit_line_tls_exact():
    t = np.linspace(0, 100, 50)
    pts = np.c_[10 + 3 * t, 20 + t]
    abc = fit_line_tls(pts)
    assert np.abs(pts @ abc[:2] + abc[2]).max() < 1e-3
    assert abc[0] ** 2 + abc[1] ** 2 == pytest.approx(1.0)


# Angles follow the image convention with near horizontal lines close to zero
def test_line_angle():
    assert line_angle_deg(*true_line((0, 0), (100, 0))[:2]) == pytest.approx(0.0, abs=1e-9)
    assert abs(line_angle_deg(*true_line((0, 0), (0, 100))[:2])) == pytest.approx(90.0, abs=1e-9)
    assert line_angle_deg(*true_line((0, 0), (100, 10))[:2]) == pytest.approx(np.degrees(np.arctan(0.1)))


# Collinear pieces merge into one cluster and a parallel line far away stays separate
def test_merge_segments():
    segs = np.array([[0, 100, 200, 102], [250, 104.5, 500, 107], [0, 160, 500, 165]], float)
    clusters = merge_segments(segs, 2.0, 8.0)
    assert sorted(map(sorted, clusters)) == [[0, 1], [2]]


# Near vertical segments with theta on both sides of the wrap merge into one cluster
def test_merge_segments_wraparound():
    segs = np.array([[100, 0, 100.5, 300], [100.5, 310, 100, 600]], float)
    th, rho = segments_to_theta_rho(segs)
    assert np.all((th >= 0) & (th < np.pi))
    assert len(merge_segments(segs, 2.0, 8.0)) == 1


# Refined lines land within a tenth of a pixel of the true sub pixel centerlines
def test_detect_lines_subpixel():
    truth = [((20.0, 100.3), (580.0, 112.7)), ((30.0, 300.6), (570.0, 290.2)),
             ((150.2, 20.0), (60.7, 380.0)), ((440.4, 20.0), (530.9, 380.0))]
    mask = render_mask(truth)
    lines, _ = detect_lines(mask, load_config())
    assert len(lines) == 4
    for p0, p1 in truth:
        pts = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * np.linspace(0.1, 0.9, 20)[:, None]
        best = min(np.abs(l.distance(pts)).max() for l in lines)
        assert best < 0.1


# Lines are split into the baseline and sideline families by their angle
def test_families():
    truth = [((20.0, 100.0), (580.0, 112.0)), ((150.0, 20.0), (60.0, 380.0)), ((440.0, 20.0), (530.0, 380.0))]
    lines, _ = detect_lines(render_mask(truth), load_config())
    fams = sorted(l.family for l in lines)
    assert fams == ["baseline", "sideline", "sideline"]


# A sideline that misses the common vanishing point is marked low confidence
def test_vanishing_point_flags_outlier():
    vp = np.array([300.0, -500.0])
    side = []
    for x in (100.0, 250.0, 400.0, 520.0):
        abc = true_line(vp, (x, 380.0))
        x_top = vp[0] + (x - vp[0]) * (20.0 - vp[1]) / (380.0 - vp[1])
        side.append(Line(*abc, "sideline", 500, np.array([[x, 380.0], [x_top, 20.0]])))
    bad = true_line((560.0, 20.0), (500.0, 380.0))
    side.append(Line(*bad, "sideline", 100, np.array([[560.0, 20.0], [500.0, 380.0]])))
    assert np.allclose(vanishing_point(side[:4]), vp, atol=1e-6)
    check_vanishing_point(side, 3.0)
    assert [l.confident for l in side] == [True, True, True, True, False]


# Intersections use the homogeneous cross product and parallel lines give None
def test_intersect():
    l1 = Line(*true_line((0, 50), (100, 50)), "baseline", 1, np.zeros((2, 2)))
    l2 = Line(*true_line((30, 0), (30, 100)), "sideline", 1, np.zeros((2, 2)))
    l3 = Line(*true_line((0, 80), (100, 80)), "baseline", 1, np.zeros((2, 2)))
    assert np.allclose(intersect(l1, l2), [30, 50])
    assert intersect(l1, l3) is None


# Candidate keypoints appear at true intersections within a fraction of a pixel and not in empty space
def test_candidate_keypoints():
    truth = [((20.0, 100.3), (580.0, 112.7)), ((150.2, 20.0), (60.7, 380.0)), ((440.4, 20.0), (530.9, 380.0)),
             ((30.0, 300.6), (300.0, 296.0))]
    mask = render_mask(truth)
    cfg = load_config()
    lines, _ = detect_lines(mask, cfg)
    kps, _ = candidate_keypoints(lines, mask, cfg)
    T = [true_line(*t) for t in truth]
    expected = [np.cross(T[0], T[1]), np.cross(T[0], T[2]), np.cross(T[3], T[1])]
    for e in expected:
        e = e[:2] / e[2]
        assert min(np.linalg.norm(k.uv_lines - e) for k in kps) < 0.2
    far_end = np.cross(T[3], T[2])
    far_end = far_end[:2] / far_end[2]
    assert all(np.linalg.norm(k.uv_lines - far_end) > 5 for k in kps)
