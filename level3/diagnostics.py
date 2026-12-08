from __future__ import annotations

import math
from numbers import Integral
from typing import Any

import numpy as np

from level2.io_schema import STATE_DETECTED, STATE_PREDICTED, BallTrack

from .evaluate import evaluate_result, match_events
from .integration import AlignedPair
from .io_schema import BounceReference, BounceResult


_METHODS = {"baseline": "velocity_change_baseline", "piecewise": "piecewise_quadratic"}
_RESULT_KEYS = tuple(f"{source}_{method}" for source in ("reference", "tracker") for method in _METHODS)


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _largest_run(mask: np.ndarray) -> int:
    largest = current = 0
    for missing in mask:
        current = current + 1 if missing else 0
        largest = max(largest, current)
    return largest


def _raw_data(track: BallTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    track.validate()
    detected = track.df["state"].to_numpy() == STATE_DETECTED
    predicted = track.df["state"].to_numpy() == STATE_PREDICTED
    xy = track.df[["x_raw", "y_raw"]].to_numpy(dtype=float)
    if not np.isfinite(xy[detected]).all():
        raise ValueError("raw detected positions must be finite")
    ids = track.df["track_id"].to_numpy(dtype=float)
    return detected, predicted, xy, ids


def _quality(
    detected: np.ndarray,
    predicted: np.ndarray,
    ids: np.ndarray,
    known: np.ndarray,
    errors: np.ndarray,
    tolerance: float,
) -> dict[str, Any]:
    n = len(detected)
    both = detected & known
    measured_errors = errors[both]
    n_known = int(known.sum())
    n_detected = int(detected.sum())
    n_paired = int(both.sum())
    n_correct = int(np.count_nonzero(measured_errors <= tolerance))
    observed_ids = ids[detected]
    # Compare successive measured observations, even across a dropout. An
    # unavailable ID breaks the comparison; it is not evidence of a switch.
    valid_ids = np.isfinite(observed_ids) & (observed_ids >= 0) & (observed_ids == np.floor(observed_ids))
    switches = int(np.count_nonzero(
        valid_ids[1:] & valid_ids[:-1] & (observed_ids[1:] != observed_ids[:-1])
    ))
    # Divide before summing/averaging so finite distances cannot overflow
    # merely because several observations contribute to a summary.
    mean_error = math.fsum(float(error) / n_paired for error in measured_errors) if n_paired else None
    median_error = None
    if n_paired:
        ordered_errors = np.sort(measured_errors)
        middle = n_paired // 2
        median_error = (float(ordered_errors[middle]) if n_paired % 2 else
                        float(ordered_errors[middle - 1]) / 2 + float(ordered_errors[middle]) / 2)
    return {
        "n_frames": n,
        "reference_known_frames": n_known,
        "reference_unknown_frames": n - n_known,
        "raw_detected_frames": n_detected,
        "raw_coverage": _fraction(n_detected, n),
        "raw_coverage_on_reference_known_frames": _fraction(n_paired, n_known),
        "predicted_frames": int(predicted.sum()),
        "predicted_fraction": _fraction(int(predicted.sum()), n),
        "missing_observations": n - n_detected,
        "absent_frames": int(np.count_nonzero(~detected & ~predicted)),
        "missing_reference_known_observations": int(np.count_nonzero(known & ~detected)),
        "paired_raw_observations": n_paired,
        "unscored_raw_detections": int(np.count_nonzero(detected & ~known)),
        "correct_position_frames": n_correct,
        "correct_position_recall": _fraction(n_correct, n_known),
        "position_tolerance_px": tolerance,
        "measured_positions_above_tolerance": n_paired - n_correct,
        "mean_measured_center_error_px": mean_error,
        "median_measured_center_error_px": median_error,
        "max_measured_center_error_px": float(measured_errors.max()) if n_paired else None,
        "largest_missing_run": _largest_run(~detected),
        "largest_absent_run": _largest_run(~detected & ~predicted),
        "track_switches": switches,
        "unknown_track_id_observations": int(np.count_nonzero(~valid_ids)),
    }


def diagnose_pair(
    pair: AlignedPair,
    reference: BounceReference,
    results: dict[str, BounceResult],
    *,
    window_frames: int = 8,
    position_tolerance_px: float = 5.0,
    event_tolerance_frames: float = 2.0,
) -> dict[str, Any]:
    """Associate raw tracking evidence with paired event outcomes, not causes.

    Frame coordinates in inputs are aligned clip coordinates; every reported
    event also carries its original-frame coordinate. Missing oracle positions
    remain unscored, and predictions never enter measured localization errors.
    """
    if isinstance(window_frames, bool) or not isinstance(window_frames, Integral) or window_frames < 0:
        raise ValueError("window_frames must be a nonnegative integer")
    for name, value in (("position_tolerance_px", position_tolerance_px),
                        ("event_tolerance_frames", event_tolerance_frames)):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    position_tolerance_px = float(position_tolerance_px)
    event_tolerance_frames = float(event_tolerance_frames)
    if set(results) != set(_RESULT_KEYS):
        raise ValueError(f"results must contain exactly {_RESULT_KEYS}")
    reference.validate()
    case = pair.case
    if (reference.clip_id, reference.group_id, reference.split) != (case.clip_id, case.group_id, case.split):
        raise ValueError("reference identity/group/split must match the paired case")
    if pair.tracker.source != "tracker":
        raise ValueError("tracker input source must be tracker")
    allowed_sources = {"real_video": ("ground_truth",),
                       "synthetic_render": ("ground_truth", "synthetic")}.get(case.domain, ())
    if pair.oracle.source not in allowed_sources or reference.source != pair.oracle.source:
        raise ValueError("oracle/reference source must agree with the case domain")
    n = reference.n_frames
    for track in (pair.tracker, pair.oracle):
        if (track.clip_id, track.fps, len(track.df)) != (reference.clip_id, reference.fps, n):
            raise ValueError("aligned track/reference clip_id, fps, or n_frames mismatch")
    original_start = pair.alignment["original_start_frame"]
    if isinstance(original_start, bool) or not isinstance(original_start, Integral) or original_start < 0:
        raise ValueError("alignment original_start_frame must be a nonnegative integer")
    original_start = int(original_start)
    if pair.alignment["original_end_frame"] != original_start + n - 1 or pair.alignment["n_frames"] != n:
        raise ValueError("alignment range must match the full paired reference span")

    detected, predicted, xy, ids = _raw_data(pair.tracker)
    known, _, oracle_xy, _ = _raw_data(pair.oracle)
    both = detected & known
    errors = np.zeros(n, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = xy[both] - oracle_xy[both]
        errors[both] = np.hypot(delta[:, 0], delta[:, 1])
    if not np.isfinite(errors[both]).all():
        raise ValueError("measured localization error must be finite")

    metrics = {}
    matches = {}
    for key in _RESULT_KEYS:
        result = results[key]
        result.validate()
        source, method = key.split("_", 1)
        if result.source != (pair.oracle.source if source == "reference" else "tracker"):
            raise ValueError(f"{key} source does not match its input")
        if result.method != _METHODS[method]:
            raise ValueError(f"{key} method must be {_METHODS[method]}")
        metrics[key] = evaluate_result(result, reference, event_tolerance_frames)
        matches[key] = match_events(result.events, reference.events, event_tolerance_frames)
    for method in _METHODS:
        if results[f"reference_{method}"].config_hash != results[f"tracker_{method}"].config_hash:
            raise ValueError(f"{method} paired results must use the same configuration")

    def local_quality(frame: float) -> dict[str, Any]:
        start = max(0, math.ceil(frame - window_frames))
        end = min(n - 1, math.floor(frame + window_frames))
        selection = slice(start, end + 1)
        quality = _quality(detected[selection], predicted[selection], ids[selection],
                           known[selection], errors[selection], position_tolerance_px)
        frames = np.arange(start, end + 1)
        raw = detected[selection]
        oracle_raw = known[selection]
        quality.update({
            "start_frame": start if len(frames) else None,
            "end_frame": end if len(frames) else None,
            "original_start_frame": original_start + start if len(frames) else None,
            "original_end_frame": original_start + end if len(frames) else None,
            "raw_support_before": int(np.count_nonzero(raw & (frames < frame))),
            "raw_support_after": int(np.count_nonzero(raw & (frames > frame))),
            "reference_raw_support_before": int(np.count_nonzero(oracle_raw & (frames < frame))),
            "reference_raw_support_after": int(np.count_nonzero(oracle_raw & (frames > frame))),
        })
        return quality

    def outcome(key: str, ref_index: int) -> dict[str, Any]:
        result = results[key]
        event = reference.events[ref_index]
        candidate_index = next((candidate for candidate, truth in matches[key] if truth == ref_index), None)
        if candidate_index is not None:
            candidate = result.events[candidate_index]
            return {
                "status": "matched", "result_status": result.status,
                "candidate_index": candidate_index, "frame": float(candidate.frame),
                "original_frame": original_start + float(candidate.frame),
                "t_sec": float(candidate.t_sec),
                "absolute_frame_error": float(abs(candidate.frame - event.frame)),
                "absolute_time_error_sec": float(abs(candidate.t_sec - event.t_sec)),
                "reason": None,
            }
        outside = result.evaluated_frame_range is not None and not (
            result.evaluated_frame_range[0] <= event.frame <= result.evaluated_frame_range[1]
        )
        unknown = result.status == "unknown" or outside
        return {
            "status": "unknown" if unknown else "missed", "result_status": result.status,
            "candidate_index": None,
            "reason": "outside_evaluated_frame_range" if outside else result.reason,
        }

    reference_rows = []
    for ref_index, event in enumerate(reference.events):
        local = local_quality(event.frame)
        outcomes = {key: outcome(key, ref_index) for key in _RESULT_KEYS}
        flags = []
        for present, flag in (
            (local["missing_observations"], "missing_raw_observations"),
            (local["predicted_frames"], "predicted_positions_present"),
            (local["track_switches"], "track_id_change"),
            (local["measured_positions_above_tolerance"], "measured_position_error_above_tolerance"),
            (local["reference_unknown_frames"], "oracle_positions_unavailable"),
            (not local["raw_support_before"] or not local["raw_support_after"], "missing_two_sided_raw_support"),
        ):
            if present:
                flags.append(flag)
        paired_evidence = {}
        for method in _METHODS:
            oracle_status = outcomes[f"reference_{method}"]["status"]
            tracker_status = outcomes[f"tracker_{method}"]["status"]
            degradation = oracle_status == "matched" and tracker_status != "matched"
            oracle_failure = oracle_status != "matched"
            paired_evidence[method] = {
                "reference_outcome": oracle_status, "tracker_outcome": tracker_status,
                "tracker_degradation_signal": degradation,
                "reference_input_failure": oracle_failure,
            }
            if degradation:
                flags.append(f"tracker_degradation_signal:{method}")
            if oracle_failure:
                flags.append(f"reference_input_failure:{method}")
        reference_rows.append({
            "reference_index": ref_index, "frame": float(event.frame),
            "original_frame": original_start + float(event.frame), "t_sec": float(event.t_sec),
            "observation_window": local, "outcomes": outcomes,
            "paired_method_evidence": paired_evidence, "diagnostic_flags": flags,
        })

    false_positives = {}
    for key in _RESULT_KEYS:
        source, method = key.split("_", 1)
        matched_indices = {candidate for candidate, _ in matches[key]}
        oracle_key = f"reference_{method}"
        oracle_matches = {candidate for candidate, _ in matches[oracle_key]}
        rows = []
        for index, candidate in enumerate(results[key].events):
            if index in matched_indices:
                continue
            nearby = []
            if source == "tracker":
                for oracle_index, other in enumerate(results[oracle_key].events):
                    distance = float(abs(other.frame - candidate.frame))
                    if distance <= event_tolerance_frames:
                        nearby.append({
                            "candidate_index": oracle_index, "frame": float(other.frame),
                            "original_frame": original_start + float(other.frame), "t_sec": float(other.t_sec),
                            "distance_frames": distance, "matched_to_reference": oracle_index in oracle_matches,
                        })
            rows.append({
                "candidate_index": index, "frame": float(candidate.frame),
                "original_frame": original_start + float(candidate.frame), "t_sec": float(candidate.t_sec),
                "nearby_reference_input_candidate": bool(nearby) if source == "tracker" else None,
                "reference_input_candidates": nearby,
                "association": ("reference_input_unmatched_candidate" if source == "reference" else
                                "also_present_with_reference_input" if nearby else "tracker_input_only_candidate"),
                "observation_window": local_quality(candidate.frame),
            })
        false_positives[key] = rows

    quality = _quality(detected, predicted, ids, known, errors, position_tolerance_px)
    quality["measurement_note"] = (
        "Raw coverage uses all aligned frames; known-position coverage and correct-position recall use only "
        "oracle raw-detected frames. Localization errors are conditional on paired raw detections. "
        "Predictions count as missing measured observations. Oracle-unknown detections are unscored, not "
        "positional false positives. Track switches compare successive raw-detected IDs across gaps; "
        "unavailable IDs break comparison."
    )
    return {
        "clip_id": case.clip_id, "group_id": case.group_id, "split": case.split, "domain": case.domain,
        "tracking_quality": quality, "reference_events": reference_rows,
        "false_positive_events": false_positives, "evaluation": metrics,
        "window_frames": int(window_frames), "event_tolerance_frames": event_tolerance_frames,
        "attribution_note": (
            "Flags describe evidence associations, not unique causes. A tracker-degradation signal requires "
            "a matched reference-input result and a missed/unknown tracker-input counterpart using the same "
            "method and configuration. Reference-input failures may reflect unavailable oracle positions or "
            "event-model ambiguity; neither is resolved by this report. False-positive events are unmatched "
            "model candidates, not proof of false ball detections or racket hits. Nearby reference-input "
            "candidates suggest shared event-model ambiguity but do not establish causality. Unknown outcomes "
            "remain false negatives in evaluation metrics. Event frame coordinates include original-frame anchors."
        ),
    }
