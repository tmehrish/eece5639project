import cv2
import numpy as np

from level1.background import compute_background, median_background, sample_evenly
from level1.config import load_config


# Builds a small static court frame and noisy copies with a moving player rectangle
def synthetic_clip(n=30, seed=0):
    rng = np.random.default_rng(seed)
    bg = np.full((72, 128, 3), (40, 120, 60), np.uint8)
    cv2.line(bg, (10, 60), (118, 60), (255, 255, 255), 1)
    frames = []
    for i in range(n):
        f = bg.copy()
        x = int(5 + i * 3) % 120
        cv2.rectangle(f, (x, 30), (x + 8, 65), (20, 20, 200), -1)
        f = np.clip(f.astype(int) + rng.integers(-3, 4, f.shape), 0, 255).astype(np.uint8)
        frames.append(f)
    return bg, frames


# The temporal median removes a moving player and recovers the background
def test_median_removes_moving_player():
    bg, frames = synthetic_clip()
    est, static_ok, _ = median_background(frames, cut_threshold=20.0)
    assert static_ok
    assert np.abs(est.astype(int) - bg.astype(int)).max() <= 3


# A clip that switches to a different scene is flagged as a likely cut
def test_cut_detected():
    _, a = synthetic_clip(15)
    b = [np.full_like(f, 200) for f in a[:15]]
    _, static_ok, worst = median_background(a + b, cut_threshold=20.0)
    assert not static_ok and worst > 20


# Even sampling includes both ends and returns everything when n exceeds the list length
def test_sample_evenly():
    assert sample_evenly(list(range(100)), 5) == [0, 25, 50, 74, 99]
    assert sample_evenly([1, 2], 5) == [1, 2]


# A short clip folder uses all of its frames
def test_compute_background_on_folder(tmp_path):
    _, frames = synthetic_clip(10)
    for i, f in enumerate(frames):
        cv2.imwrite(str(tmp_path / f"{i:04d}.png"), f)
    cfg = load_config()
    res = compute_background(tmp_path, cfg)
    assert len(res.frame_paths) == 10
    assert res.image.shape == frames[0].shape
