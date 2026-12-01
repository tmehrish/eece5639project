import json

import numpy as np
import pandas as pd
import pytest

from level2.io_schema import STATE_DETECTED, STATE_PREDICTED, BallTrack, track_from_labels


# Small label table in the loader format
def _labels(n=10):
    x = np.linspace(100, 200, n)
    x[3] = np.nan
    return pd.DataFrame({"frame": range(n), "file": [f"{i:04d}.jpg" for i in range(n)],
                         "visibility": [0 if np.isnan(v) else 1 for v in x], "x": x, "y": x / 2, "status": 0})


def test_roundtrip(tmp_path):
    t = track_from_labels("game7_Clip1", _labels(), 30)
    u = BallTrack.load(t.save(tmp_path / "a.csv"))
    assert u.clip_id == "game7_Clip1" and u.fps == 30 and u.source == "ground_truth"
    np.testing.assert_allclose(u.df["x"], t.df["x"], atol=1e-3)
    frames, xy = u.raw_points()
    assert len(frames) == 9 and xy.shape == (9, 2)


def test_rejects_inconsistent_rows():
    t = BallTrack.empty("c", 5, 30)
    t.df.loc[2, "state"] = STATE_DETECTED
    with pytest.raises(ValueError):
        t.validate()
    t = BallTrack.empty("c", 5, 30)
    t.df.loc[2, ["x", "y", "x_raw", "y_raw"]] = [1, 2, 1, 2]
    t.df.loc[2, "state"] = STATE_PREDICTED
    with pytest.raises(ValueError):
        t.validate()


def test_rejects_other_schema_version(tmp_path):
    p = track_from_labels("c", _labels(), 30).save(tmp_path / "a.csv")
    lines = p.read_text().splitlines()
    meta = json.loads(lines[0][2:])
    meta["schema_version"] = "0.1"
    p.write_text("\n".join(["# " + json.dumps(meta)] + lines[1:]))
    with pytest.raises(ValueError):
        BallTrack.load(p)
