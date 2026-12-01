import json
from pathlib import Path

import numpy as np
import pytest

from level1 import court_model as cm
from level1.config import load_config, resolve_path
from level1.homography import apply_homography, dlt_homography


# Court length to doubles and singles width ratios and service line positions match ITF dimensions
def test_dimension_ratios():
    kp = cm.KEYPOINTS
    length = kp[2, 1] - kp[0, 1]
    doubles = kp[1, 0] - kp[0, 0]
    singles = kp[6, 0] - kp[4, 0]
    assert length / doubles == pytest.approx(23.77 / 10.97, rel=1e-12)
    assert length / singles == pytest.approx(23.77 / 8.23, rel=1e-12)
    assert kp[12, 0] == pytest.approx(10.97 / 2)
    assert kp[8, 1] == pytest.approx(11.885 - 6.40)


# Keypoint order matches the TennisCourtDetector court_reference pixel coordinates
def test_keypoint_order_matches_tcd_reference():
    ref = np.array([
        [286, 561], [1379, 561], [286, 2935], [1379, 2935],
        [423, 561], [423, 2935], [1242, 561], [1242, 2935],
        [423, 1110], [1242, 1110], [423, 2386], [1242, 2386],
        [832, 1110], [832, 2386],
    ], dtype=float)
    scale = np.array([10.97 / (1379 - 286), 23.77 / (2935 - 561)])
    ref_m = (ref - ref[0]) * scale
    assert np.max(np.abs(ref_m - cm.KEYPOINTS)) < 0.03


# The model fits real TCD labels with small residuals which only happens with the right order
def test_keypoint_order_on_real_tcd_labels():
    try:
        root = resolve_path(load_config(), "tcd_root")
    except Exception:
        pytest.skip("no config")
    f = Path(root) / "data_train.json"
    if not f.exists():
        pytest.skip("TCD dataset not available")
    data = json.load(open(f))[:200]
    med = []
    for e in data:
        uv = np.asarray(e["kps"], float)
        H = dlt_homography(cm.KEYPOINTS, uv)
        med.append(np.median(np.linalg.norm(apply_homography(H, cm.KEYPOINTS) - uv, axis=1)))
    assert np.median(med) < 3.0


# Near and far keypoints split the 14 keypoints at the net
def test_near_far_partition():
    assert sorted(cm.NEAR_KEYPOINTS + cm.FAR_KEYPOINTS) == list(range(1, 15))
    for k in cm.NEAR_KEYPOINTS:
        assert cm.keypoint(k)[1] > cm.NET_Y
    for k in cm.FAR_KEYPOINTS:
        assert cm.keypoint(k)[1] < cm.NET_Y


# All lines exist and the net is off plane and matching families cover the on plane lines
def test_lines_and_net():
    m = cm.CourtModel()
    names = {l.name for l in m.lines()}
    assert names == {"far_baseline", "near_baseline", "far_service", "near_service", "left_doubles",
                     "right_doubles", "left_singles", "right_singles", "center_service", "net"}
    assert not m.line("net").on_plane
    assert "net" not in {l.name for l in m.lines(on_plane_only=True)}
    assert set(cm.MATCH_BASELINE_FAMILY) | set(cm.MATCH_SIDELINE_FAMILY) == names - {"net"}
    for n in cm.MATCH_BASELINE_FAMILY:
        assert m.line(n).family == "baseline"
    for n in cm.MATCH_SIDELINE_FAMILY:
        assert m.line(n).family == "sideline"


# Centerlines sit half a line width inward of the outer edges and the center service line is centered
def test_centerline_and_outer_edge():
    m = cm.CourtModel(baseline_width=0.10, other_width=0.05)
    assert m.outer_edge("far_baseline")[0, 1] == 0.0
    assert m.centerline("far_baseline")[0, 1] == pytest.approx(0.05)
    assert m.centerline("near_baseline")[0, 1] == pytest.approx(23.77 - 0.05)
    assert m.centerline("left_singles")[0, 0] == pytest.approx(1.37 + 0.025)
    assert m.centerline("right_singles")[0, 0] == pytest.approx(9.60 - 0.025)
    assert m.centerline("center_service")[0, 0] == pytest.approx(5.485)


# The boundary_lines function returns the singles outer edges with unit lines and inward pointing normals
def test_boundary_lines_are_outer_edges():
    b = cm.CourtModel(0.10, 0.05).boundary_lines()
    assert set(b) == {"far_baseline", "near_baseline", "left_singles", "right_singles"}
    assert b["left_singles"]["p0"][0] == pytest.approx(1.37)
    assert b["right_singles"]["p0"][0] == pytest.approx(9.60)
    for v in b.values():
        a, bb, _ = v["line"]
        assert a * a + bb * bb == pytest.approx(1.0)
        mid = (v["p0"] + v["p1"]) / 2
        assert np.dot(np.array([5.485, 11.885]) - mid, v["inside_normal"]) > 0


# The mask paints every keypoint and leaves box interiors empty and has correct band widths and area
def test_model_mask():
    m = cm.CourtModel(0.05, 0.05)
    s = 50.0
    mask = m.model_mask(s, margin_m=1.0)
    assert mask.dtype == np.uint8
    assert mask.shape[1] == int(np.ceil(12.97 * s)) + 1
    T = m.mask_transform(s, 1.0)
    for xy in cm.KEYPOINTS:
        c = T @ np.array([*xy, 1.0])
        u, v = int(c[0] + 0.5), int(c[1] + 0.5)
        assert mask[v - 1: v + 2, u - 1: u + 2].any()
    c = T @ np.array([3.0, 8.0, 1.0])
    assert mask[int(c[1]), int(c[0])] == 0
    col = mask[:, int((T @ [3.0, 0, 1])[0])]
    top = int((T @ [0, 0, 1])[1])
    assert 2 <= (col[top - 3: top + 6] > 0).sum() <= 3
    length = sum(np.linalg.norm(np.diff(m.outer_edge(l.name), axis=0)) for l in m.lines(True))
    s_fine = 200.0
    area = (m.model_mask(s_fine) > 0).sum()
    assert area == pytest.approx(length * 0.05 * s_fine ** 2, rel=0.05)
