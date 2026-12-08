from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import least_squares

from level2.io_schema import BallTrack, track_from_labels
from level3.bounce import detect_bounces
from level3.config import FitConfig
from level3.fit import detect_bounces_piecewise
from level3.io_schema import BounceResult


def _track(xy, times=None, missing=()):
    xy = np.asarray(xy)
    labels = pd.DataFrame({"frame": np.arange(len(xy)), "x": xy[:, 0], "y": xy[:, 1]})
    track = track_from_labels("fit-clip", labels, 30.0, source="synthetic")
    if times is not None:
        track.df["t_sec"] = times
    if len(missing):
        track.df.loc[list(missing), ["x", "y", "x_raw", "y_raw"]] = np.nan
        track.df.loc[list(missing), "state"] = "none"
        track.df.loc[list(missing), "track_id"] = -1
    track.validate()
    return track


def _piecewise(times, contact, before=(120.0, 280.0), after=(150.0, -350.0),
               acceleration_before=(40.0, 140.0), acceleration_after=(-20.0, 80.0)):
    d = np.asarray(times) - contact
    v = np.where((d <= 0)[:, None], before, after)
    a = np.where((d <= 0)[:, None], acceleration_before, acceleration_after)
    return np.array([300.0, 400.0]) + v * d[:, None] + 0.5 * a * d[:, None] ** 2


def _flight(times):
    d = np.asarray(times) - np.mean(times)
    return np.column_stack((250 + 130 * d + 15 * d * d, 350 - 180 * d * d))


def test_fractional_contact_and_derivatives_recover_accelerating_flight():
    times = np.arange(37) / 30
    contact = 17.35 / 30
    track = _track(_piecewise(times, contact), times)
    result = detect_bounces_piecewise(track)
    assert result.status == "bounce_detected"
    assert result.method == "piecewise_quadratic"
    assert len(result.events) == 1
    event = result.events[0]
    assert event.frame == pytest.approx(17.35, abs=0.015)
    assert event.t_sec == pytest.approx(contact, abs=0.0005)
    np.testing.assert_allclose(event.image_xy, (300, 400), atol=0.05)
    diagnostic = next(d for d in result.fit_diagnostics if d.accepted)
    np.testing.assert_allclose(diagnostic.velocity_before_px_s, (120, 280), atol=0.5)
    np.testing.assert_allclose(diagnostic.velocity_after_px_s, (150, -350), atol=0.5)
    before = np.asarray(diagnostic.velocity_before_px_s)
    after = np.asarray(diagnostic.velocity_after_px_s)
    assert event.velocity_change_px_s == pytest.approx(np.linalg.norm(after - before))
    expected_turn = np.degrees(np.arccos(np.dot(before, after) / np.linalg.norm(before) / np.linalg.norm(after)))
    assert event.turn_deg == pytest.approx(expected_turn)
    assert diagnostic.stability_span_frames is not None
    assert diagnostic.stability_span_frames < 0.05
    assert diagnostic.n_before >= FitConfig().min_support
    assert diagnostic.n_after >= FitConfig().min_support


def test_speed_impulse_without_direction_reversal_is_proposed_independently():
    times = np.arange(37) / 30
    xy = _piecewise(times, 17.35 / 30, before=(110, 30), after=(650, 150),
                    acceleration_before=(0, 0), acceleration_after=(0, 0))
    track = _track(xy, times)
    assert not detect_bounces(track).events  # Strict baseline angle gate misses it.
    result = detect_bounces_piecewise(track)
    assert result.status == "bounce_detected"
    assert len(result.events) == 1
    assert result.events[0].frame == pytest.approx(17.35, abs=0.03)
    assert result.events[0].turn_deg < 5


def test_smooth_apex_and_linear_flight_do_not_force_a_split():
    times = np.arange(33) / 30
    for xy in (_flight(times), np.column_stack((100 + 100 * times, 200 + 80 * times))):
        result = detect_bounces_piecewise(_track(xy, times))
        assert result.status == "no_bounce"
        assert result.events == []
        assert result.fit_diagnostics
        assert all(not d.accepted for d in result.fit_diagnostics)
        assert all(d.penalized_gain < FitConfig().min_penalized_gain for d in result.fit_diagnostics)
        assert all(d.stability_span_frames is None for d in result.fit_diagnostics)


def test_noise_and_isolated_outlier_preserve_supported_contact():
    times = np.arange(37) / 30
    xy = _piecewise(times, 17.35 / 30)
    xy += np.random.default_rng(527).normal(0, 0.15, xy.shape)
    xy[15] += (9, -8)
    result = detect_bounces_piecewise(_track(xy, times))
    assert result.status == "bounce_detected"
    assert len(result.events) == 1
    assert result.events[0].frame == pytest.approx(17.35, abs=0.3)
    accepted = next(d for d in result.fit_diagnostics if d.accepted)
    assert accepted.piecewise_rmse_px > 1  # The real outlier is not erased from diagnostics.
    assert accepted.piecewise_loss < accepted.smooth_loss


def test_isolated_glitch_in_smooth_flight_is_not_an_event():
    times = np.arange(33) / 30
    xy = _flight(times)
    xy[16] += (18, -23)
    result = detect_bounces_piecewise(_track(xy, times))
    assert result.events == []
    assert not any(d.accepted for d in result.fit_diagnostics)


def test_raw_measurements_not_filtered_positions_determine_output():
    times = np.arange(37) / 30
    contact_xy = _piecewise(times, 17.35 / 30)
    track = _track(contact_xy, times)
    track.df[["x", "y"]] = _flight(times)
    result = detect_bounces_piecewise(track)
    assert result.status == "bounce_detected"
    assert result.events[0].frame == pytest.approx(17.35, abs=0.03)
    smooth = _track(_flight(times), times)
    smooth.df[["x", "y"]] = contact_xy
    assert detect_bounces_piecewise(smooth).status == "no_bounce"


def test_predicted_only_and_empty_tracks_are_unknown():
    times = np.arange(33) / 30
    track = _track(_piecewise(times, 15.35 / 30), times)
    track.df["state"] = "predicted"
    track.df[["x_raw", "y_raw"]] = np.nan
    for candidate in (track, BallTrack.empty("empty", 0, 30), BallTrack.empty("none", 33, 30)):
        result = detect_bounces_piecewise(candidate)
        assert result.status == "unknown"
        assert not result.events
        assert not result.fit_diagnostics


def test_low_coverage_cannot_be_filled_with_predictions():
    times = np.arange(37) / 30
    track = _track(_piecewise(times, 17.35 / 30), times, missing=range(0, 37, 2))
    result = detect_bounces_piecewise(track)
    assert result.status == "unknown"
    assert result.reason == "low_detection_coverage"
    assert result.n_detected == 18


@pytest.mark.parametrize("discontinuity", ["long_gap", "track_switch"])
def test_event_at_discontinuity_is_unknown_not_a_spanning_fit(discontinuity):
    times = np.arange(37) / 30
    track = _track(_piecewise(times, 17.35 / 30), times,
                   missing=range(14, 22) if discontinuity == "long_gap" else ())
    if discontinuity == "track_switch":
        track.df.loc[18:, "track_id"] = 2
    result = detect_bounces_piecewise(track)
    assert result.status == "unknown"
    assert not result.events
    for diagnostic in result.fit_diagnostics:
        if discontinuity == "long_gap":
            assert diagnostic.window_end_sec < times[14] or diagnostic.window_start_sec > times[21]
        else:
            assert diagnostic.window_end_sec <= times[17] or diagnostic.window_start_sec >= times[18]


def test_irregular_times_nonzero_origin_and_missing_frame_use_full_timeline():
    times = 1.75 + np.r_[0, np.cumsum(np.linspace(0.021, 0.057, 36))]
    fractional_frame = 17.37
    contact = float(np.interp(fractional_frame, np.arange(37), times))
    track = _track(_piecewise(times, contact), times, missing=(7, 17))
    result = detect_bounces_piecewise(track)
    assert result.status == "bounce_detected"
    event = result.events[0]
    assert event.t_sec == pytest.approx(contact, abs=0.0005)
    assert event.frame == pytest.approx(fractional_frame, abs=0.02)
    assert event.frame == pytest.approx(np.interp(event.t_sec, times, np.arange(37)))
    assert abs(event.frame - event.t_sec * track.fps) > 20
    assert result.n_detected == 35


def test_strict_stability_rejects_real_support_sensitive_refits():
    times = np.arange(33) / 30
    xy = _piecewise(times, 15.35 / 30)
    xy += np.random.default_rng(21).normal(0, 0.12, xy.shape)
    cfg = replace(FitConfig(), max_stability_frames=1e-10)
    result = detect_bounces_piecewise(_track(xy, times), cfg)
    assert result.status == "unknown"
    assert not result.events
    rejected = [d for d in result.fit_diagnostics if d.reason == "unstable_contact_time"]
    assert rejected
    assert all(d.stability_span_frames > cfg.max_stability_frames for d in rejected)
    assert all(not d.accepted for d in rejected)


def test_insufficient_two_sided_support_and_edge_impulse_are_not_clean_negatives():
    short_times = np.arange(9) / 30
    short = detect_bounces_piecewise(_track(_piecewise(short_times, 4.35 / 30), short_times))
    assert short.status == "unknown"
    times = np.arange(33) / 30
    edge = detect_bounces_piecewise(_track(_piecewise(times, 1.35 / 30), times))
    assert edge.status == "unknown"
    assert not edge.events


def test_diagnostic_losses_are_real_robust_fits_and_roundtrip(tmp_path):
    times = np.arange(33) / 30
    xy = _piecewise(times, 15.35 / 30)
    cfg = FitConfig()
    result = detect_bounces_piecewise(_track(xy, times), cfg)
    diagnostic = next(d for d in result.fit_diagnostics if d.accepted)
    mask = (times >= diagnostic.window_start_sec) & (times <= diagnostic.window_end_sec)
    u = times[mask] - np.mean(times[mask])
    basis = np.column_stack((np.ones(len(u)), u, 0.5 * u * u))
    initial = np.linalg.lstsq(basis, xy[mask], rcond=None)[0]
    independent_null = least_squares(
        lambda p: ((basis @ p.reshape(3, 2) - xy[mask]) / cfg.sigma_px).ravel(),
        initial.ravel(), loss="soft_l1", max_nfev=cfg.max_nfev)
    assert diagnostic.smooth_loss == pytest.approx(2 * independent_null.cost, rel=1e-5)
    assert diagnostic.piecewise_loss < 1e-5
    assert diagnostic.piecewise_rmse_px < 1e-3
    assert diagnostic.penalized_gain == pytest.approx(
        diagnostic.smooth_loss - diagnostic.piecewise_loss - 5 * cfg.penalty_per_parameter)
    assert diagnostic.window_start_sec < diagnostic.t_sec < diagnostic.window_end_sec
    assert len([d for d in result.fit_diagnostics if d.accepted]) == len(result.events)
    assert any(d.reason == "duplicate_candidate" for d in result.fit_diagnostics)
    path = result.save(tmp_path / "prediction.json")
    restored = BounceResult.load(path)
    assert restored.events == result.events
    assert restored.fit_diagnostics == result.fit_diagnostics


def test_more_than_one_supported_event_survives_spacing():
    times = np.arange(53) / 30
    # Three constant-velocity segments, continuous at both subframe impulses.
    xy = np.column_stack((100 + 100 * times, 300 + 250 * times))
    xy[:, 1] -= 650 * np.maximum(times - 15.35 / 30, 0)
    xy[:, 1] += 750 * np.maximum(times - 36.4 / 30, 0)
    result = detect_bounces_piecewise(_track(xy, times))
    assert result.status == "bounce_detected"
    assert [e.frame for e in result.events] == pytest.approx([15.35, 36.4], abs=0.03)


@pytest.mark.parametrize("defect", ["duplicate_time", "nan_time", "negative_time", "infinite_position"])
def test_invalid_inputs_fail_explicitly(defect):
    times = np.arange(33) / 30
    track = _track(_piecewise(times, 15.35 / 30), times)
    if defect == "duplicate_time":
        track.df.loc[3, "t_sec"] = track.df.loc[2, "t_sec"]
    elif defect == "nan_time":
        track.df.loc[3, "t_sec"] = np.nan
    elif defect == "negative_time":
        track.df.loc[0, "t_sec"] = -1
    else:
        track.df.loc[3, "x_raw"] = np.inf
    with pytest.raises(ValueError, match="timestamps|finite coordinates"):
        detect_bounces_piecewise(track)


def test_optimizer_budget_exhaustion_is_not_reported_as_a_clean_negative():
    times = np.arange(33) / 30
    xy = _piecewise(times, 15.35 / 30)
    xy += np.random.default_rng(92).normal(0, 0.2, xy.shape)
    result = detect_bounces_piecewise(_track(xy, times), replace(FitConfig(), max_nfev=1))
    assert result.status == "unknown"
    assert not result.events
    assert any(d.reason == "optimizer_failed" for d in result.fit_diagnostics)
    assert all(not d.accepted for d in result.fit_diagnostics)
