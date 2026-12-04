from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .io_schema import BounceEvent, BounceReference, BounceResult, ReferenceEvent


def match_events(
    predicted: list[BounceEvent],
    reference: list[ReferenceEvent],
    tolerance_frames: float,
) -> list[tuple[int, int]]:
    """Maximize one-to-one matches, then minimize their absolute frame error."""
    if not math.isfinite(tolerance_frames) or tolerance_frames < 0:
        raise ValueError("tolerance_frames must be finite and nonnegative")
    if not predicted or not reference:
        return []

    predicted_frames = np.asarray([event.frame for event in predicted], dtype=float)
    reference_frames = np.asarray([event.frame for event in reference], dtype=float)
    errors = np.abs(predicted_frames[:, None] - reference_frames[None, :])
    valid = errors <= tolerance_frames
    # Every assignment has min(n_predictions, n_references) edges. Each valid
    # edge costs at most one, so one invalid edge must cost more than their
    # entire possible sum to prioritize cardinality over timing accuracy.
    invalid_cost = float(min(len(predicted), len(reference)) + 1)
    costs = np.full(errors.shape, invalid_cost)
    costs[valid] = errors[valid] / tolerance_frames if tolerance_frames else 0.0
    predicted_indices, reference_indices = linear_sum_assignment(costs)
    return [
        (int(predicted_index), int(reference_index))
        for predicted_index, reference_index in zip(predicted_indices, reference_indices)
        if valid[predicted_index, reference_index]
    ]


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return precision, recall, f1


def _mean(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def evaluate_result(
    result: BounceResult,
    reference: BounceReference,
    tolerance_frames: float = 2.0,
) -> dict[str, Any]:
    """Evaluate accepted events without dropping unknown or negative clips.

    False-positive clips are reference-negative clips with accepted events.
    Seconds are measured from event timestamps, not inferred from frame errors.
    """
    for name in ("clip_id", "fps", "n_frames"):
        if getattr(result, name) != getattr(reference, name):
            raise ValueError(f"Result/reference {name} mismatch")

    matches = match_events(result.events, reference.events, tolerance_frames)
    tp = len(matches)
    fp = len(result.events) - tp
    fn = len(reference.events) - tp
    precision, recall, f1 = _prf(tp, fp, fn)
    frame_errors = [
        float(abs(result.events[predicted].frame - reference.events[truth].frame))
        for predicted, truth in matches
    ]
    time_errors = [
        float(abs(result.events[predicted].t_sec - reference.events[truth].t_sec))
        for predicted, truth in matches
    ]
    negative = not reference.events
    return {
        "clip_id": result.clip_id,
        "status": result.status,
        "source": result.source,
        "split": reference.split,
        "group_id": reference.group_id,
        "n_predicted_events": len(result.events),
        "n_reference_events": len(reference.events),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "timing_errors_frames": frame_errors,
        "timing_errors_sec": time_errors,
        "mean_timing_error_frames": _mean(frame_errors),
        "mean_timing_error_sec": _mean(time_errors),
        "unknown": result.status == "unknown",
        "negative_clip": negative,
        "false_positive_clip": negative and bool(result.events),
        "correct_negative_clip": negative and result.status == "no_bounce",
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool event counts and matched timing errors across all supplied clips."""
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    precision, recall, f1 = _prf(tp, fp, fn)
    frame_errors = [error for row in rows for error in row["timing_errors_frames"]]
    time_errors = [error for row in rows for error in row["timing_errors_sec"]]
    n_unknown = sum(bool(row["unknown"]) for row in rows)
    return {
        "n_clips": len(rows),
        "n_unknown_clips": n_unknown,
        "n_negative_clips": sum(bool(row["negative_clip"]) for row in rows),
        "n_false_positive_clips": sum(bool(row["false_positive_clip"]) for row in rows),
        "n_correct_negative_clips": sum(bool(row["correct_negative_clip"]) for row in rows),
        "prediction_coverage": (len(rows) - n_unknown) / len(rows) if rows else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_timing_error_frames": _mean(frame_errors),
        "mean_timing_error_sec": _mean(time_errors),
    }


def compare_methods(results_by_method: dict[str, list[BounceResult]],
                    references: list[BounceReference], tolerance_frames: float = 2.0) -> dict[str, Any]:
    """Compare full-event metrics and timing on identical matched reference identities."""
    if len(results_by_method) < 2:
        raise ValueError("comparison requires at least two methods")
    truth = {reference.clip_id: reference for reference in references}
    if len(truth) != len(references):
        raise ValueError("duplicate reference clip_id in comparison")
    summaries, errors = {}, {}
    for name, results in results_by_method.items():
        by_clip = {result.clip_id: result for result in results}
        if len(by_clip) != len(results) or by_clip.keys() != truth.keys():
            raise ValueError(f"{name}: comparison requires the same unique clips and references")
        rows, event_errors = [], {}
        for clip_id, reference in truth.items():
            result = by_clip[clip_id]
            rows.append(evaluate_result(result, reference, tolerance_frames))
            for predicted, actual in match_events(result.events, reference.events, tolerance_frames):
                event, target = result.events[predicted], reference.events[actual]
                event_errors[(clip_id, actual)] = (abs(event.frame - target.frame),
                                                  abs(event.t_sec - target.t_sec))
        summaries[name] = summarize(rows)
        errors[name] = event_errors
    common = set.intersection(*(set(values) for values in errors.values()))
    return {
        "n_clips": len(references),
        "n_reference_events": sum(len(reference.events) for reference in references),
        "methods": summaries,
        "n_common_matched_events": len(common),
        "common_matched_timing": {
            name: {
                "mean_error_frames": _mean([values[key][0] for key in sorted(common)]),
                "mean_error_sec": _mean([values[key][1] for key in sorted(common)]),
            }
            for name, values in errors.items()
        },
        "timing_scope": "intersection of matched reference-event identities; full metrics retain every clip",
    }
