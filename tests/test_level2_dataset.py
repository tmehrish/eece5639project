import cv2
import numpy as np

from level2.config import load_splits
from level2.dataset import load_labels


def test_load_labels_tracknet_format(tmp_path):
    d = tmp_path / "game1" / "Clip1"
    d.mkdir(parents=True)
    for i in range(4):
        cv2.imwrite(str(d / f"{i:04d}.jpg"), np.zeros((8, 8, 3), np.uint8))
    (d / "Label.csv").write_text("file name,visibility,x-coordinate,y-coordinate,status\n"
                                 "0000.jpg,1,10,20,0\n0001.jpg,0,,,\n0002.jpg,3,12,22,0\n0003.jpg,1,14,24,2\n")
    lab = load_labels(d)
    assert list(lab["frame"]) == [0, 1, 2, 3]
    assert np.isnan(lab.loc[1, "x"]) and lab.loc[2, "visibility"] == 3 and lab.loc[3, "status"] == 2


def test_splits_accept_lists_and_ranges(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("dev: [1, game2, 3-4]\nval:\n  games: '7-8'\n")
    s = load_splits(p)
    assert s["dev"] == ["game1", "game2", "game3", "game4"] and s["val"] == ["game7", "game8"]
