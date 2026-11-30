import numpy as np
import pytest

from level1 import synth
from level1.background import median_background
from level1.config import load_config


# Shared config for the end to end tests
@pytest.fixture(scope="module")
def cfg():
    return load_config()


# A short synthetic clip with moving players shared by the clip tests
@pytest.fixture(scope="module")
def clip(cfg):
    return synth.generate_scene(21, cfg, n_frames=45)


# A DLT fit to exact true keypoints gives zero boundary error which validates the scoring harness
def test_oracle_exact_keypoints(cfg):
    scenes = [synth.generate_scene(s, cfg) for s in (31, 32)]
    rows = synth.evaluate_estimator(synth.oracle_estimator(0.0, tuple(range(1, 15)), 0), scenes, cfg)
    assert all(r["ok"] for r in rows)
    assert max(r["boundary"]["max"] for r in rows) < 1e-6
    assert max(max(r["keypoint_px"]) for r in rows) < 1e-6


# Keypoint noise produces boundary error that grows with the noise level
def test_oracle_noise_grows(cfg):
    scenes = [synth.generate_scene(s, cfg) for s in (33, 34)]
    ids = tuple(range(1, 15))
    small = synth.evaluate_estimator(synth.oracle_estimator(0.2, ids, 0), scenes, cfg)
    large = synth.evaluate_estimator(synth.oracle_estimator(2.0, ids, 0), scenes, cfg)
    assert np.mean([r["boundary"]["mean"] for r in small]) < np.mean([r["boundary"]["mean"] for r in large])


# An estimator that fails is recorded as not ok instead of crashing the harness
def test_failed_estimator_recorded(cfg):
    rows = synth.evaluate_estimator(lambda scene: None, [synth.generate_scene(35, cfg)], cfg)
    assert rows == [{"scene_id": "synth_35", "surface": rows[0]["surface"], "ok": False}]


# Clip frames share one camera and the players move between frames
def test_clip_frames_move(clip):
    assert len(clip.frames) == 45
    diff = np.abs(clip.frames[0].astype(int) - clip.frames[-1].astype(int)).mean(axis=2)
    assert (diff > 60).sum() > 100


# The median background of a synthetic clip matches the clean player free reference
def test_background_recovers_reference(clip):
    bg, static_ok, _ = median_background(clip.frames, cut_threshold=20.0)
    assert static_ok
    err = np.abs(bg.astype(int) - clip.reference.astype(int)).mean(axis=2)
    assert err.mean() < 3.0
    assert np.percentile(err, 99.5) < 25
