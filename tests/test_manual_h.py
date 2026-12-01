import json

import numpy as np
import pytest

from level1 import api
from level1.annotate_corners import ClickSession, parse_games
from level1.config import load_config
from level1.court_model import KEYPOINTS
from level1.homography import apply_homography
from level1.io_schema import Level1Result
from level1.manual_h import (build_manual_result, check_corner_layout, compute_manual_H, export_all,
                             repeatability)

H_C2I = np.array([[52.0, 18.0, 420.0], [0.0, 9.0, 180.0], [0.0, 0.028, 1.0]])


# Returns simulated clicks for the given keypoint IDs under H_C2I with optional pixel noise
def clicks(ids, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    uv = apply_homography(H_C2I, KEYPOINTS[np.array(ids) - 1]) + rng.normal(0, noise, (len(ids), 2))
    return {i: tuple(p) for i, p in zip(ids, uv)}


# Returns an annotation record in the annotate_corners file format built from simulated clicks
def annotation(ids, clip_id="game7_Clip1", noise=0.0, seed=0, mode="corners"):
    pts = clicks(ids, noise, seed)
    return {"clip_id": clip_id, "mode": mode, "annotator": "test", "image_size": [1280, 720],
            "static_check": True, "points": {str(k): list(v) for k, v in pts.items()}}


# The test homography puts the court inside a 1280x720 image in a valid broadcast layout
def test_ground_truth_is_broadcast_like():
    uv = apply_homography(H_C2I, KEYPOINTS[:4])
    assert check_corner_layout({k + 1: tuple(p) for k, p in enumerate(uv)}) == []
    assert np.all((uv >= 0) & (uv <= [1280, 720]))


# Four exact corner clicks recover the true homography
def test_compute_manual_H_four_corners():
    mh = compute_manual_H(clicks([1, 2, 3, 4]))
    assert np.allclose(apply_homography(mh.H_court2img, KEYPOINTS), apply_homography(H_C2I, KEYPOINTS), atol=1e-6)
    assert mh.rms_px < 1e-6
    assert mh.H_img2court[2, 2] == pytest.approx(1.0)


# All 14 noisy clicks give a least squares fit with residuals at the noise level
def test_compute_manual_H_full_least_squares():
    mh = compute_manual_H(clicks(list(range(1, 15)), noise=0.5))
    assert len(mh.ids) == 14
    assert 0.1 < mh.rms_px < 1.0


# Corner clicks made in the wrong order are reported
def test_corner_layout_catches_swapped_clicks():
    pts = clicks([1, 2, 3, 4])
    pts[1], pts[2] = pts[2], pts[1]
    assert check_corner_layout(pts)
    pts = clicks([1, 2, 3, 4])
    pts[1], pts[3] = pts[3], pts[1]
    assert check_corner_layout(pts)


# A manual result has every schema field and survives a save and load round trip
def test_build_and_roundtrip(tmp_path):
    cfg = load_config()
    res = build_manual_result(annotation([1, 2, 3, 4]), cfg)
    assert res.source == "manual" and res.status == "ok"
    assert np.allclose(res.H_img2court_manual, res.H_img2court)
    assert res.validation["reproj_rms_px"] is None
    path = res.save(tmp_path / "game7_Clip1.json")
    raw = json.load(open(path))
    for key in ("schema_version", "clip_id", "source", "status", "static_check", "image_size", "H_img2court",
                "H_court2img", "H_img2court_manual", "H_img2court_ballplane", "keypoints_px", "inlier_ids",
                "validation", "uncertainty", "camera", "config_hash", "git_commit"):
        assert key in raw, key
    assert raw["H_img2court_ballplane"] is None and raw["uncertainty"] is None
    back = api.load_level1(path)
    assert isinstance(back, Level1Result)
    assert np.allclose(back.H_img2court, res.H_img2court)
    assert back.keypoints_px == res.keypoints_px


# The image_to_court and court_to_image functions are inverses and position_sigma_cm refuses a result without a map
def test_api_mapping_roundtrip():
    res = build_manual_result(annotation([1, 2, 3, 4]), load_config())
    uv = apply_homography(H_C2I, KEYPOINTS)
    xy = api.image_to_court(uv, res.H_img2court)
    assert np.allclose(xy, KEYPOINTS, atol=1e-6)
    assert np.allclose(api.court_to_image(xy, res.H_court2img), uv, atol=1e-6)
    assert api.image_to_court(uv[0], res.H_img2court).shape == (1, 2)
    assert set(api.boundary_lines()) == {"far_baseline", "near_baseline", "left_singles", "right_singles"}
    with pytest.raises(ValueError):
        api.position_sigma_cm(xy, res)


# Export writes good annotations and reports bad ones instead of crashing
def test_export_reports_bad_annotation(tmp_path):
    cfg = load_config()
    cfg["paths"]["outputs_dir"] = str(tmp_path / "out")
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    json.dump(annotation([1, 2, 3, 4]), open(good, "w"))
    a = annotation([1, 2, 3, 4], clip_id="game7_Clip2")
    a["points"]["1"], a["points"]["2"] = a["points"]["2"], a["points"]["1"]
    json.dump(a, open(bad, "w"))
    written, failed = export_all([good, bad], cfg)
    assert [p.name for p in written] == ["game7_Clip1.json"]
    assert len(failed) == 1 and "suspicious" in failed[0][1]


# Repeated 1 px noisy clicks give sigma_px near 1 and mixed clips are rejected
def test_repeatability():
    anns = [annotation([1, 2, 3, 4], noise=1.0, seed=s) for s in range(40)]
    stats = repeatability(anns)
    assert set(stats) == {1, 2, 3, 4}
    for s in stats.values():
        assert s["n"] == 40
        assert s["sigma_px"] == pytest.approx(1.0, rel=0.3)
    with pytest.raises(ValueError):
        repeatability([annotation([1, 2, 3, 4]), annotation([1, 2, 3, 4], clip_id="game8_Clip1")])


# Corners mode records clicks in order and supports undo and forbids skipping and ignores extra clicks
def test_click_session_corners():
    s = ClickSession((1, 2, 3, 4), allow_skip=False)
    assert s.current == 1
    s.click(1, 1)
    s.click(2, 2)
    assert s.current == 3
    assert not s.skip()
    s.undo()
    assert s.current == 2
    s.undo()
    s.undo()
    assert s.current == 1 and not s.points
    for k, uv in clicks([1, 2, 3, 4]).items():
        s.click(*uv)
    assert s.done and s.save_problems() == []
    s.click(0, 0)
    assert len(s.clicked()) == 4


# Full mode allows skipping points and stores them as null and undo reopens the last one
def test_click_session_full_with_skips():
    s = ClickSession(tuple(range(1, 15)), allow_skip=True)
    truth = clicks(list(range(1, 15)))
    for k in range(1, 15):
        if k in (5, 9):
            assert s.skip()
        else:
            s.click(*truth[k])
    assert s.done
    jp = s.json_points()
    assert jp["5"] is None and jp["9"] is None and len(jp) == 14
    assert s.save_problems() == []
    s.undo()
    assert s.current == 14 and s.save_problems()


# A session with fewer than 4 clicked points cannot be saved
def test_click_session_rejects_too_few():
    s = ClickSession(tuple(range(1, 15)), allow_skip=True)
    truth = clicks([1, 2, 3])
    for k in range(1, 15):
        if k in truth:
            s.click(*truth[k])
        else:
            s.skip()
    assert any("at least 4" in p for p in s.save_problems())


# Game specs with ranges and lists are parsed into sorted game numbers
def test_parse_games():
    assert parse_games("7-10") == [7, 8, 9, 10]
    assert parse_games("1,3,5-6") == [1, 3, 5, 6]
