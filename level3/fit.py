from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from level2.io_schema import BallTrack, STATE_DETECTED

from .config import FitConfig
from .io_schema import BounceEvent, BounceResult, FitDiagnostics


@dataclass
class _Comparison:
    time: float
    position: np.ndarray
    before: np.ndarray
    after: np.ndarray
    smooth_loss: float
    piecewise_loss: float
    smooth_rmse: float
    piecewise_rmse: float
    gain: float
    n_before: int
    n_after: int
    reason: str | None


def _soft_loss(residual: np.ndarray) -> float:
    # Algebraically soft_l1 rho, without cancellation near a perfect fit.
    squared = residual * residual
    return float(np.sum(2 * squared / (np.sqrt(1 + squared) + 1)))


def _event_basis(u: np.ndarray, tau: float) -> np.ndarray:
    d = u - tau
    pre = u <= tau
    return np.column_stack((np.ones(len(u)), d * pre, 0.5 * d * d * pre,
                            d * ~pre, 0.5 * d * d * ~pre))


def _linear_jacobian(basis: np.ndarray, sigma: float) -> np.ndarray:
    return (basis[:, None, :, None] * np.eye(2)[None, :, None, :]).reshape(
        2 * len(basis), 2 * basis.shape[1]) / sigma


def _fit_window(times: np.ndarray, xy: np.ndarray, cfg: FitConfig) -> _Comparison | None:
    """Compare six-parameter smooth and eleven-parameter continuous models."""
    if len(times) < 2 * cfg.min_support + 1:
        return None
    origin = float((times[0] + times[-1]) / 2)
    scale = float((times[-1] - times[0]) / 2)
    u = (times - origin) / scale
    offset = np.median(xy, axis=0)
    points = xy - offset
    sigma = cfg.sigma_px
    smooth_basis = np.column_stack((np.ones(len(u)), u, 0.5 * u * u))
    smooth_jac = _linear_jacobian(smooth_basis, sigma)
    initial = np.linalg.lstsq(smooth_basis, points, rcond=None)[0].ravel()

    def smooth_residual(parameters: np.ndarray) -> np.ndarray:
        return ((smooth_basis @ parameters.reshape(3, 2) - points) / sigma).ravel()

    # SciPy's robust loss scales dense Jacobians in place; preserve the template.
    smooth = least_squares(smooth_residual, initial, jac=lambda _: smooth_jac.copy(),
                           loss="soft_l1", max_nfev=cfg.max_nfev)
    lower = float(u[cfg.min_support - 1])
    upper = float(np.nextafter(u[-cfg.min_support], lower))
    if lower >= upper:
        return None
    # Score the linear conditional fits first; optimize only a few good seeds.
    boundaries = np.r_[lower, u[(u > lower) & (u < upper)], upper]
    seeds = (boundaries[:-1] + boundaries[1:]) / 2
    initials = []
    for tau in seeds:
        basis = _event_basis(u, float(tau))
        coefficients = np.linalg.lstsq(basis, points, rcond=None)[0]
        initials.append((_soft_loss((basis @ coefficients - points) / sigma),
                         np.r_[coefficients.ravel(), tau]))

    def event_residual(parameters: np.ndarray) -> np.ndarray:
        basis = _event_basis(u, float(parameters[-1]))
        return ((basis @ parameters[:10].reshape(5, 2) - points) / sigma).ravel()

    def event_jacobian(parameters: np.ndarray) -> np.ndarray:
        tau = float(parameters[-1])
        coefficients = parameters[:10].reshape(5, 2)
        pre = u <= tau
        velocity = np.where(pre[:, None], coefficients[1], coefficients[3])
        acceleration = np.where(pre[:, None], coefficients[2], coefficients[4])
        dtau = -(velocity + acceleration * (u - tau)[:, None]) / sigma
        return np.column_stack((_linear_jacobian(_event_basis(u, tau), sigma), dtau.ravel()))

    bounds = (np.r_[np.full(10, -np.inf), lower], np.r_[np.full(10, np.inf), upper])
    fits = [least_squares(event_residual, seed, jac=event_jacobian, bounds=bounds,
                          loss="soft_l1", max_nfev=cfg.max_nfev)
            for _, seed in sorted(initials, key=lambda item: item[0])[:3]]
    finite = [fit for fit in fits if np.isfinite(fit.fun).all() and np.isfinite(fit.x).all()]
    if not finite or not np.isfinite(smooth.fun).all() or not np.isfinite(smooth.x).all():
        return None
    # A failed low-cost iterate cannot displace a successfully converged fit.
    converged = [fit for fit in finite if fit.success]
    event = min(converged or finite, key=lambda fit: _soft_loss(fit.fun))
    coefficients = event.x[:10].reshape(5, 2)
    tau = float(event.x[-1])
    before, after = coefficients[1] / scale, coefficients[3] / scale
    errors = event.fun.reshape(-1, 2) * sigma
    inliers = np.linalg.norm(errors, axis=1) <= 3 * sigma
    pre = u <= tau
    n_before = int(np.count_nonzero(inliers & pre))
    n_after = int(np.count_nonzero(inliers & ~pre))
    smooth_loss, piecewise_loss = _soft_loss(smooth.fun), _soft_loss(event.fun)
    gain = smooth_loss - piecewise_loss - cfg.penalty_per_parameter * 5
    reason = None
    if not smooth.success or not event.success:
        reason = "optimizer_failed"
    elif gain < cfg.min_penalized_gain:
        reason = "insufficient_penalized_gain"
    elif np.linalg.norm(after - before) < cfg.min_velocity_change_px_s:
        reason = "small_velocity_change"
    elif n_before < cfg.min_support or n_after < cfg.min_support:
        reason = "insufficient_two_sided_inliers"
    elif np.count_nonzero(~inliers) / len(inliers) > cfg.max_outlier_fraction:
        reason = "excessive_outliers"
    elif np.linalg.norm(before) * np.linalg.norm(after) <= np.finfo(float).eps:
        reason = "undefined_velocity_direction"
    return _Comparison(
        time=float(origin + tau * scale), position=coefficients[0] + offset,
        before=before, after=after, smooth_loss=smooth_loss, piecewise_loss=piecewise_loss,
        smooth_rmse=float(np.sqrt(np.mean((smooth.fun * sigma) ** 2))),
        piecewise_rmse=float(np.sqrt(np.mean(errors ** 2))), gain=gain,
        n_before=n_before, n_after=n_after, reason=reason)


def _unsupported_edge(times: np.ndarray, xy: np.ndarray, cfg: FitConfig) -> bool:
    """Flag unresolved edge impulses; never use this to propose/accept events."""
    if len(times) < 3:
        return False
    velocity = np.diff(xy, axis=0) / np.diff(times)[:, None]
    delta_t = np.diff((times[:-1] + times[1:]) / 2)
    delta_v = np.diff(velocity, axis=0)
    acceleration = np.median(delta_v / delta_t[:, None], axis=0)
    residual = np.linalg.norm(delta_v - delta_t[:, None] * acceleration, axis=1)
    threshold = max(cfg.min_velocity_change_px_s, 6 * float(np.median(residual)))
    indices = np.flatnonzero(residual > threshold) + 1
    return bool(np.any((indices < cfg.min_support) | (indices >= len(times) - cfg.min_support)))


def _turn(before: np.ndarray, after: np.ndarray) -> float:
    denominator = float(np.linalg.norm(before) * np.linalg.norm(after))
    return math.degrees(math.acos(float(np.clip(np.dot(before, after) / denominator, -1, 1))))


def detect_bounces_piecewise(track: BallTrack, cfg: FitConfig | None = None) -> BounceResult:
    """Fit image-space impulse candidates, not certified physical ground contacts.

    Only raw detected samples enter a fit. All derivatives use actual seconds;
    event frames interpolate the full original timeline, including missing rows.
    Stability is sensitivity to changed support, not a confidence interval.
    """
    cfg = cfg or FitConfig()
    track.validate()
    if not math.isfinite(track.fps) or track.fps <= 0:
        raise ValueError("track fps must be finite and positive")
    timeline = track.df["t_sec"].to_numpy(float)
    if not np.isfinite(timeline).all() or np.any(timeline < 0) or np.any(np.diff(timeline) <= 0):
        raise ValueError("track timestamps must be finite, nonnegative and strictly increasing")
    observed = track.df["state"].to_numpy() == STATE_DETECTED
    all_frames = track.df["frame"].to_numpy()
    frames = all_frames[observed]
    times = timeline[observed]
    xy = track.df.loc[observed, ["x_raw", "y_raw"]].to_numpy(float)
    ids = track.df.loc[observed, "track_id"].to_numpy()
    if not np.isfinite(xy).all():
        raise ValueError("raw detections must have finite coordinates")
    n = len(timeline)
    common = dict(clip_id=track.clip_id, fps=track.fps, n_frames=n, source=track.source,
                  n_detected=len(frames), method="piecewise_quadratic")
    minimum = 2 * cfg.min_support + 1
    if len(frames) < minimum:
        return BounceResult(**common, status="unknown", reason="insufficient_observations")
    if len(frames) / n < cfg.min_detected_fraction:
        return BounceResult(**common, status="unknown", reason="low_detection_coverage")
    cuts = np.flatnonzero((np.diff(frames) > cfg.max_gap_frames) | (ids[1:] != ids[:-1])) + 1
    segments = np.split(np.arange(len(frames)), cuts)
    diagnostics: list[FitDiagnostics] = []
    candidates: list[tuple[BounceEvent, int, float, float]] = []
    evaluated = []
    uncertain = False
    unsupported = False
    for indices in segments:
        f, t, p = frames[indices], times[indices], xy[indices]
        unsupported |= _unsupported_edge(t, p, cfg)
        if len(indices) < minimum:
            uncertain = True
            continue
        # The final center closes the tail even when the stride does not divide it.
        centers = list(range(cfg.min_support, len(indices) - cfg.min_support, cfg.candidate_stride))
        last = len(indices) - cfg.min_support - 1
        if not centers or centers[-1] != last:
            centers.append(last)
        windows = set()
        for center in centers:
            lo, hi = max(0, center - cfg.window_radius), min(len(t), center + cfg.window_radius + 1)
            if (lo, hi) in windows:
                continue
            windows.add((lo, hi))
            fit = _fit_window(t[lo:hi], p[lo:hi], cfg)
            if fit is None:
                uncertain = True
                continue
            evaluated.append((int(f[lo + cfg.min_support - 1]), int(f[hi - cfg.min_support])))
            frame = float(np.interp(fit.time, timeline, all_frames))
            reason = fit.reason
            span = None
            if reason is None:
                # Each refit re-estimates both quadratics AND contact time from
                # changed observations; no fixed-tau or copied uncertainty.
                refit_times = [fit.time]
                for left, right in ((lo + 1, hi), (lo, hi - 1), (lo + 1, hi - 1)):
                    other = _fit_window(t[left:right], p[left:right], cfg)
                    if other is not None and other.reason is None:
                        refit_times.append(other.time)
                if len(refit_times) < 3:
                    reason = "insufficient_stability_support"
                else:
                    refit_frames = np.interp(refit_times, timeline, all_frames)
                    span = float(np.ptp(refit_frames))
                    if span > cfg.max_stability_frames:
                        reason = "unstable_contact_time"
            if reason not in (None, "insufficient_penalized_gain", "small_velocity_change"):
                uncertain = True
            diagnostic = FitDiagnostics(
                frame=frame, t_sec=fit.time, image_xy=tuple(map(float, fit.position)),
                velocity_before_px_s=tuple(map(float, fit.before)),
                velocity_after_px_s=tuple(map(float, fit.after)),
                window_start_sec=float(t[lo]), window_end_sec=float(t[hi - 1]),
                n_before=fit.n_before, n_after=fit.n_after,
                smooth_loss=fit.smooth_loss, piecewise_loss=fit.piecewise_loss,
                penalized_gain=fit.gain, smooth_rmse_px=fit.smooth_rmse,
                piecewise_rmse_px=fit.piecewise_rmse, stability_span_frames=span,
                accepted=reason is None, reason=reason)
            index = len(diagnostics)
            diagnostics.append(diagnostic)
            if reason is None:
                event = BounceEvent(frame=frame, t_sec=fit.time, image_xy=diagnostic.image_xy,
                                    velocity_change_px_s=float(np.linalg.norm(fit.after - fit.before)),
                                    turn_deg=_turn(fit.before, fit.after))
                fit_quality = fit.piecewise_loss / (2 * (hi - lo) - 11)
                candidates.append((event, index, fit_quality, fit.gain))
    accepted: list[BounceEvent] = []
    # Gain compares models on one window, not event locations on different data.
    # Rank competing windows by residual per remaining degree of freedom first.
    for event, index, _, _ in sorted(candidates, key=lambda item: (item[2], -item[3], item[0].frame)):
        if all(abs(event.frame - other.frame) > cfg.min_event_spacing_frames for other in accepted):
            accepted.append(event)
        else:
            diagnostics[index] = replace(diagnostics[index], accepted=False, reason="duplicate_candidate")
    common["fit_diagnostics"] = diagnostics
    if evaluated:
        common["evaluated_frame_range"] = (min(a for a, _ in evaluated), max(b for _, b in evaluated))
    if accepted:
        return BounceResult(**common, status="bounce_detected", events=sorted(accepted, key=lambda e: e.frame))
    if not evaluated:
        return BounceResult(**common, status="unknown", reason="insufficient_contiguous_observations")
    if len(cuts) or frames[0] > cfg.max_gap_frames or n - 1 - frames[-1] > cfg.max_gap_frames:
        return BounceResult(**common, status="unknown", reason="track_discontinuity")
    if uncertain:
        return BounceResult(**common, status="unknown", reason="unsupported_or_unstable_fit")
    if unsupported:
        return BounceResult(**common, status="unknown", reason="event_without_two_sided_support")
    return BounceResult(**common, status="no_bounce")
