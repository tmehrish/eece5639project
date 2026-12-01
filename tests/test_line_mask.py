import cv2
import numpy as np

from level1.config import load_config
from level1.line_mask import compute_line_mask, farin_mask, hsv_mask, remove_small_components, tophat_response


# Draws a green court with one thin white line and one wide white block and one thin red line
def scene():
    img = np.full((200, 300, 3), (60, 130, 70), np.uint8)
    cv2.line(img, (20, 50), (280, 50), (240, 240, 240), 3)
    cv2.rectangle(img, (20, 100), (120, 180), (240, 240, 240), -1)
    cv2.line(img, (150, 150), (280, 150), (40, 40, 230), 3)
    return img


# The HSV test keeps white and rejects the saturated red line and the green court
def test_hsv_mask():
    m = hsv_mask(scene(), 70, 140)
    assert m[50, 150] == 255
    assert m[150, 200] == 0
    assert m[10, 10] == 0


# The top hat keeps the thin line and suppresses the interior of a wide bright block
def test_tophat_keeps_thin_structures():
    gray = cv2.cvtColor(scene(), cv2.COLOR_BGR2GRAY)
    r = tophat_response(gray, 13, "rect")
    assert r[50, 150] > 100
    assert r[140, 70] < 5


# The final mask has the thin white line and nothing from the block interior or the red line
def test_compute_line_mask():
    lm = compute_line_mask(scene(), load_config())
    assert lm.mask[50, 150] == 255
    assert lm.mask[140, 70] == 0
    assert lm.mask[150, 200] == 0
    assert lm.mask.dtype == np.uint8 and set(np.unique(lm.mask)) <= {0, 255}


# The Farin test fires on a thin line in either direction and not on flat ground
def test_farin_mask():
    g = np.full((60, 60), 80, np.uint8)
    g[30, :] = 200
    g[:, 10] = 200
    f = farin_mask(g, 4, 15)
    assert f[30, 40] == 255 and f[45, 10] == 255
    assert f[50, 50] == 0


# Small specks are removed while long lines survive
def test_remove_small_components():
    m = np.zeros((50, 50), np.uint8)
    m[10, 5:45] = 255
    m[30, 30] = 255
    out = remove_small_components(m, 5)
    assert out[10, 20] == 255 and out[30, 30] == 0


# The optional region limit clears the top part of the mask
def test_roi_limit():
    cfg = load_config()
    cfg["mask"]["roi_top_frac"] = 0.5
    lm = compute_line_mask(scene(), cfg)
    assert lm.mask[50, 150] == 0
