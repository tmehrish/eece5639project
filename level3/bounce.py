from __future__ import annotations

import math

import numpy as np

from level2.io_schema import BallTrack, STATE_DETECTED

from .config import BaselineConfig
from .io_schema import BounceEvent, BounceResult


def _segment_candidates(frames: np.ndarray, times: np.ndarray, xy: np.ndarray,
                        cfg: BaselineConfig) -> tuple[list[BounceEvent], bool]:
    """Detect a localized velocity impulse, not a smooth ballistic turning point."""
    if len(frames) < 3:
        return [], False
    velocity = np.diff(xy, axis=0) / np.diff(times)[:, None]
    velocity_times = (times[:-1] + times[1:]) / 2
    delta_v = np.diff(velocity, axis=0)
    delta_t = np.diff(velocity_times)
    acceleration = delta_v / delta_t[:, None]
    w = cfg.window
    events = []
    for i in range(w, len(frames) - w):
        before, after = velocity[i - w:i], velocity[i:i + w]
        v_before, v_after = np.median(before, axis=0), np.median(after, axis=0)
        speed_before, speed_after = float(np.linalg.norm(v_before)), float(np.linalg.norm(v_after))
        if min(speed_before, speed_after) <= max(cfg.min_speed_px_s, 1e-12):
            continue
        cosine = np.dot(v_before, v_after) / (speed_before * speed_after)
        turn = math.degrees(math.acos(float(np.clip(cosine, -1, 1))))
        if turn < cfg.min_turn_deg:
            continue
        # Exclude the candidate's own impulse when estimating smooth acceleration/noise.
        neighbor_acc = np.concatenate((acceleration[i - w:i - 1], acceleration[i:i + w - 1]))
        background_acc = np.median(neighbor_acc, axis=0)
        neighbor_dv = np.concatenate((delta_v[i - w:i - 1], delta_v[i:i + w - 1]))
        neighbor_dt = np.concatenate((delta_t[i - w:i - 1], delta_t[i:i + w - 1]))
        noise = float(np.median(np.linalg.norm(neighbor_dv - neighbor_dt[:, None] * background_acc, axis=1)))
        impulse = float(np.linalg.norm(delta_v[i - 1] - background_acc * delta_t[i - 1]))
        if impulse >= max(cfg.min_velocity_change_px_s, cfg.noise_multiplier * noise):
            events.append(BounceEvent(frame=float(frames[i]), t_sec=float(times[i]),
                                      image_xy=(float(xy[i, 0]), float(xy[i, 1])),
                                      velocity_change_px_s=impulse, turn_deg=turn))

    # A sharp change at an edge lacks two-sided support: do not call that clip a clean negative.
    residual = np.linalg.norm(delta_v - np.median(acceleration, axis=0) * delta_t[:, None], axis=1)
    edge_threshold = max(cfg.min_velocity_change_px_s, cfg.noise_multiplier * float(np.median(residual)))
    possible = np.flatnonzero(residual >= edge_threshold) + 1
    unsupported_edge = bool(np.any((possible < w) | (possible >= len(frames) - w)))
    return events, unsupported_edge


def detect_bounces(track: BallTrack, cfg: BaselineConfig | None = None) -> BounceResult:
    """Stage 2 baseline: raw detections in, zero or more image-space candidates out.

    No event labels, filtered positions, homography, or court coordinates enter this function.
    The returned impulse/angle are diagnostics, not calibrated probabilities.
    """
    cfg = cfg or BaselineConfig()
    track.validate()
    if not math.isfinite(track.fps) or track.fps <= 0:
        raise ValueError("track fps must be finite and positive")
    times_all = track.df["t_sec"].to_numpy(float)
    if not np.isfinite(times_all).all() or np.any(np.diff(times_all) <= 0):
        raise ValueError("track timestamps must be finite and strictly increasing")
    observed = track.df["state"].to_numpy() == STATE_DETECTED
    frames, xy = track.raw_points()
    times = times_all[observed]
    ids = track.df.loc[observed, "track_id"].to_numpy()
    if not np.isfinite(xy).all():
        raise ValueError("raw detections must have finite coordinates")
    n = len(track.df)
    common = dict(clip_id=track.clip_id, fps=track.fps, n_frames=n,
                  source=track.source, n_detected=len(frames))
    if len(frames) < 2 * cfg.window + 1:
        return BounceResult(**common, status="unknown", reason="insufficient_observations")
    if len(frames) / n < cfg.min_detected_fraction:
        return BounceResult(**common, status="unknown", reason="low_detection_coverage")

    cuts = np.flatnonzero((np.diff(frames) > cfg.max_gap_frames) | (ids[1:] != ids[:-1])) + 1
    segments = np.split(np.arange(len(frames)), cuts)
    candidates, evaluated, unsupported_edge = [], [], False
    for index in segments:
        f, t, p = frames[index], times[index], xy[index]
        found, edge = _segment_candidates(f, t, p, cfg)
        candidates.extend(found)
        unsupported_edge |= edge
        if len(index) >= 2 * cfg.window + 1:
            evaluated.append((int(f[cfg.window]), int(f[-cfg.window - 1])))
    if not evaluated:
        return BounceResult(**common, status="unknown", reason="insufficient_contiguous_observations")
    common["evaluated_frame_range"] = (min(r[0] for r in evaluated), max(r[1] for r in evaluated))
    accepted = []
    for event in sorted(candidates, key=lambda e: (-e.velocity_change_px_s, e.frame)):
        if all(abs(event.frame - other.frame) > cfg.min_event_spacing_frames for other in accepted):
            accepted.append(event)
    if accepted:
        return BounceResult(**common, status="bounce_detected", events=sorted(accepted, key=lambda e: e.frame))
    if len(cuts) or frames[0] > cfg.max_gap_frames or n - 1 - frames[-1] > cfg.max_gap_frames:
        return BounceResult(**common, status="unknown", reason="track_discontinuity")
    if unsupported_edge:
        return BounceResult(**common, status="unknown", reason="event_without_two_sided_support")
    return BounceResult(**common, status="no_bounce")
