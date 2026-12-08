from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from level2.io_schema import BallTrack, track_from_labels
from level3.bounce import detect_bounces
from level3.config import BaselineConfig


def _track(xy, times=None, missing=()):
    n = len(xy)
    labels = pd.DataFrame({"frame": np.arange(n), "x": xy[:, 0], "y": xy[:, 1]})
    track = track_from_labels("clip", labels, 30.0, source="tracker")
    if times is not None:
        track.df["t_sec"] = times
    if len(missing):
        track.df.loc[missing, ["x", "y", "x_raw", "y_raw"]] = np.nan
        track.df.loc[missing, "state"] = "none"
        track.df.loc[missing, "track_id"] = -1
    track.validate()
    return track


def _bounce_xy(times, tb):
    return np.column_stack((100 + 120 * times, 400 - 240 * np.abs(times - tb) + 30 * (times - tb) ** 2))


def test_localized_turn_has_one_candidate_near_fractional_bounce():
    times = np.arange(61) / 30
    tb = 27.35 / 30
    result = detect_bounces(_track(_bounce_xy(times, tb)))
    assert result.status == "bounce_detected"
    event, = result.events
    assert abs(event.frame - tb * 30) <= 1
    assert event.t_sec == pytest.approx(times[int(event.frame)])
    np.testing.assert_allclose(event.image_xy, _bounce_xy(times, tb)[int(event.frame)])


def test_smooth_apex_is_not_a_ground_contact():
    times = np.arange(61) / 30
    xy = np.column_stack((100 + 120 * times, 300 - 200 * (times - 0.8) ** 2))
    result = detect_bounces(_track(xy))
    assert result.status == "no_bounce"
    assert result.events == []


def test_single_position_glitch_does_not_create_a_sustained_turn():
    times = np.arange(61) / 30
    xy = np.column_stack((100 + 180 * times, 200 + 30 * times))
    xy[30, 1] += 150
    result = detect_bounces(_track(xy))
    assert result.status == "no_bounce"
    assert result.events == []


def test_filtered_positions_cannot_hide_raw_bounce():
    times = np.arange(61) / 30
    track = _track(_bounce_xy(times, 27.35 / 30))
    track.df["x"] = 100 + 120 * times
    track.df["y"] = 200 + 30 * times
    result = detect_bounces(track)
    assert result.status == "bounce_detected"
    assert abs(result.events[0].frame - 27.35) <= 1


def test_predicted_positions_are_not_treated_as_measurements():
    times = np.arange(61) / 30
    track = BallTrack.empty("clip", len(times), 30)
    track.df[["x", "y"]] = _bounce_xy(times, 27.35 / 30)
    track.df["state"] = "predicted"
    track.df["track_id"] = 0
    result = detect_bounces(track)
    assert result.status == "unknown"
    assert result.n_detected == 0
    assert result.events == []


def test_missing_bounce_interval_is_unknown_not_a_clean_negative():
    times = np.arange(61) / 30
    track = _track(_bounce_xy(times, 27.35 / 30), missing=np.arange(18, 38))
    result = detect_bounces(track)
    assert result.status == "unknown"
    assert result.reason == "track_discontinuity"
    assert result.events == []


def test_track_switch_does_not_become_a_bounce():
    times = np.arange(61) / 30
    xy = np.column_stack((100 + 180 * times, 200 + 30 * times))
    xy[30:] += np.array([200, -180])
    track = _track(xy)
    track.df.loc[30:, "track_id"] = 1
    result = detect_bounces(track)
    assert result.status == "unknown"
    assert result.events == []


def test_short_gaps_keep_original_frame_numbers():
    times = np.arange(61) / 30
    track = _track(_bounce_xy(times, 27.35 / 30), missing=np.arange(0, 61, 4))
    result = detect_bounces(track, BaselineConfig(max_gap_frames=2))
    assert result.status == "bounce_detected"
    event, = result.events
    assert abs(event.frame - 27.35) <= 1
    assert track.df.loc[int(event.frame), "state"] == "detected"
    assert event.t_sec == pytest.approx(times[int(event.frame)])


def test_actual_timestamps_survive_irregular_sampling():
    times = np.r_[0, np.cumsum(np.linspace(0.016, 0.06, 60))]
    tb = times[31] + 0.01
    result = detect_bounces(_track(_bounce_xy(times, tb), times=times))
    assert result.status == "bounce_detected"
    event, = result.events
    assert abs(event.frame - 31) <= 1
    assert event.t_sec == pytest.approx(times[int(event.frame)])
    assert abs(event.t_sec - event.frame / 30) > 0.1


def test_unsupported_edge_change_is_not_called_a_clean_negative():
    times = np.arange(31) / 30
    result = detect_bounces(_track(_bounce_xy(times, 1.35 / 30)))
    assert result.status == "unknown"
    assert result.events == []


@pytest.mark.parametrize("defect", ["duplicate_time", "nan_time", "infinite_position"])
def test_invalid_measurement_values_fail_explicitly(defect):
    times = np.arange(31) / 30
    track = _track(_bounce_xy(times, 15.35 / 30))
    if defect == "duplicate_time":
        track.df.loc[3, "t_sec"] = track.df.loc[2, "t_sec"]
    elif defect == "nan_time":
        track.df.loc[3, "t_sec"] = np.nan
    else:
        track.df.loc[3, "x_raw"] = np.inf
    with pytest.raises(ValueError, match="timestamps|finite coordinates"):
        detect_bounces(track)
