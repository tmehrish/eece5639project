from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

from .contact import BallMeasurements, estimate_contact_pixel
from .call_schema import ContactReviews
from .court import CourtContext, check_ground_points, load_court_context
from .io_schema import BounceResult, _finite, _integer, _load, _save
from .line_call import call_events
from .output import output_directory


def project_events(prediction: BounceResult, court: CourtContext,
                   measurements: BallMeasurements | None = None, *,
                   max_gap_frames: int = 1, center_tolerance_px: float = 5.0,
                   timestamp_tolerance_sec: float = 0.002) -> dict:
    """Project conditional event-bottom estimates, not certified ground contacts.

    No size is inferred from tracker centers or foreground areas. Missing evidence
    remains unknown. The reported sigma covers court calibration only.
    """
    prediction.validate()
    _integer(max_gap_frames, "max_gap_frames", 1)
    _finite(center_tolerance_px, "center_tolerance_px", 0)
    _finite(timestamp_tolerance_sec, "timestamp_tolerance_sec", 0)
    if court.ready and court.clip_id != prediction.clip_id:
        raise ValueError("court and prediction clip IDs disagree")
    if measurements is not None:
        measurements.validate()
        if measurements.clip_id != prediction.clip_id:
            raise ValueError("measurement and prediction clip IDs disagree")
        if measurements.n_frames != prediction.n_frames:
            raise ValueError("measurement and prediction frame counts disagree; use prediction frame space")
        if not math.isclose(measurements.fps, prediction.fps, rel_tol=0, abs_tol=1e-9):
            raise ValueError("measurement and prediction FPS disagree")
        if court.ready and tuple(measurements.image_size) != tuple(court.image_size):
            raise ValueError("measurement and court image dimensions disagree")

    events = []
    for index, event in enumerate(prediction.events):
        contact = projection = None
        if not court.ready:
            reason = court.reason
        elif measurements is None:
            reason = "missing_ball_measurements"
        else:
            estimate = estimate_contact_pixel(
                event, measurements, max_gap_frames=max_gap_frames,
                center_tolerance_px=center_tolerance_px,
                timestamp_tolerance_sec=timestamp_tolerance_sec)
            contact = asdict(estimate)
            reason = estimate.reason
            if estimate.status == "estimated":
                mapped = court.project(estimate.image_xy_px)
                projection = asdict(mapped)
                reason = mapped.reason
        projected = projection is not None and projection["status"] == "projected"
        events.append({
            "event_index": index, "frame": float(event.frame), "t_sec": float(event.t_sec),
            "center_image_xy_px": list(event.image_xy),
            "status": "projected_candidate" if projected else "unknown",
            "reason": None if projected else reason,
            "contact": contact, "projection": projection,
        })

    n_projected = sum(row["status"] == "projected_candidate" for row in events)
    if n_projected:
        status, reason = "projected_candidates", None
    elif events:
        status, reason = "unknown", "no_projectable_candidates"
    elif prediction.status == "unknown":
        status, reason = "unknown", prediction.reason or "event_detection_unknown"
    else:
        status, reason = "no_candidates", "no_event_candidates"
    return {
        "schema_version": "1.0", "kind": "court_projection_candidates",
        "clip_id": prediction.clip_id, "fps": prediction.fps, "n_frames": prediction.n_frames,
        "source": prediction.source, "event_method": prediction.method,
        "event_status": prediction.status, "event_reason": prediction.reason,
        "status": status, "reason": reason,
        "n_candidates": len(events), "n_projected": n_projected,
        "n_unknown": len(events) - n_projected,
        "units": {"image": "pixels", "court": "meters", "geometry_uncertainty": "centimeters"},
        "frame_space": "prediction",
        "court": {"ready": court.ready, "reason": court.reason, "source": court.source,
                  "image_size": court.image_size, "bounds_m": court.bounds_m,
                  "provenance": court.provenance},
        "measurements": None if measurements is None else {
            "source": measurements.source, "domain": measurements.domain,
            "frame_space": measurements.frame_space, "n_observations": len(measurements.observations)},
        "uncertainty_scope": "court_calibration_only",
        "contact_scope": "candidate_center_plus_measured_vertical_radius; not verified physical contact",
        "events": events,
    }


def _input_record(path: Path | None) -> dict | None:
    if path is None:
        return None
    return {"path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}


def _ground_references(path: Path, clip_id: str) -> tuple[tuple[int, int], list[dict], dict]:
    payload = _load(path)
    if payload.get("clip_id") != clip_id:
        raise ValueError("ground-reference and prediction clip IDs disagree")
    image_size = payload.get("image_size")
    if not isinstance(image_size, list) or len(image_size) != 2:
        raise ValueError("ground references need image_size [width, height]")
    for value in image_size:
        _integer(value, "ground-reference image size", 1)
    points = payload.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("ground references need a nonempty points list")
    metadata = {key: value for key, value in payload.items() if key != "points"}
    return tuple(image_size), points, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project measured event-bottom candidates and court uncertainty")
    parser.add_argument("--events", type=Path, required=True, help="existing Level3 schema2.0 event prediction")
    parser.add_argument("--court-result", type=Path, required=True, help="matching Level1 JSON and relative uncertainty sidecar")
    parser.add_argument("--measurements", type=Path, help="quality-marked ball boxes in the prediction timeline")
    parser.add_argument("--manual-court-result", type=Path, help="separately paired manual Level1 result and uncertainty")
    parser.add_argument("--reject-auto-reason", help="explicit calibration rejection, e.g. a known incorrect automatic fit")
    parser.add_argument("--ground-references", type=Path, help="independently marked ground pixels and court coordinates")
    parser.add_argument("--contact-reviews", type=Path, help="contact confirmations and bounded non-geometry error regions")
    parser.add_argument("--k-sigma", type=float, default=2.0, help="geometry-only sigma multiplier, not total-error coverage")
    parser.add_argument("--output", type=Path, required=True, help="fresh or empty destination")
    args = parser.parse_args(argv)
    prediction = BounceResult.load(args.events)
    measurements = None
    measurement_error = None
    if args.measurements is not None:
        try:
            measurements = BallMeasurements.load(args.measurements)
        except FileNotFoundError:
            measurement_error = "missing_measurement_file"
    reviews, review_error = None, None
    if args.contact_reviews is not None:
        try:
            reviews = ContactReviews.load(args.contact_reviews)
        except FileNotFoundError:
            review_error = "missing_contact_review_file"
    ground_size, points, ground_metadata = None, None, None
    if args.ground_references is not None:
        ground_size, points, ground_metadata = _ground_references(args.ground_references, prediction.clip_id)
    expected_size = measurements.image_size if measurements is not None else ground_size
    if measurements is not None and ground_size is not None and tuple(measurements.image_size) != ground_size:
        raise ValueError("measurement and ground-reference image dimensions disagree")
    court = load_court_context(
        args.court_result, expected_clip_id=prediction.clip_id, expected_image_size=expected_size,
        manual_path=args.manual_court_result, reject_auto_reason=args.reject_auto_reason)
    with output_directory(args.output) as staging:
        result = project_events(prediction, court, measurements)
        result["input_files"] = {
            "events": _input_record(args.events), "court": _input_record(args.court_result),
            "manual_court": _input_record(args.manual_court_result),
            "measurements": _input_record(args.measurements),
            "ground_references": _input_record(args.ground_references)}
        result["measurement_input_error"] = measurement_error
        _save(staging / "placements.json", result)
        calls = call_events(result, court, reviews, k_sigma=args.k_sigma)
        placement_record = _input_record(staging / "placements.json")
        placement_record["path"] = str((args.output / "placements.json").resolve())
        calls["input_files"] = {"placements": placement_record, "contact_reviews": _input_record(args.contact_reviews)}
        calls["review_input_error"] = review_error
        _save(staging / "line-calls.json", calls)
        if points is not None:
            check = check_ground_points(court, points)
            check["reference_metadata"] = ground_metadata
            check["scope"] = "Independent image annotations against the declared court model; not physical centimeter certification"
            _save(staging / "ground-check.json", check)
    print(f"{prediction.clip_id}: {result['status']}; projected={result['n_projected']}/{result['n_candidates']}; "
          f"event_status={prediction.status}" + (f"; reason={result['reason']}" if result['reason'] else ""))
    print(f"Placements: {(args.output / 'placements.json').resolve()}")
    counts = calls["counts"]
    print(f"Line calls: {(args.output / 'line-calls.json').resolve()} "
          f"(in={counts['in']}, out={counts['out']}, too_close_to_call={counts['too_close_to_call']}, unknown={counts['unknown']})")
    if points is not None:
        print(f"Ground-reference check: {(args.output / 'ground-check.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
