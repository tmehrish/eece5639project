"""Conservative singles line decisions conditional on reviewed contact/error evidence."""
from __future__ import annotations

from dataclasses import asdict

from level1.api import boundary_lines

from .call_schema import ContactReviews, REQUIRED_ERRORS, placement_fingerprint
from .court import CourtContext
from .io_schema import SOURCES, _finite, _integer, _text


# Floating arithmetic only: far below any physical pixel/centimeter uncertainty.
_NUMERIC_TOL_M = 1e-10
_STATUSES = ("in", "out", "too_close_to_call", "unknown")


def _xy(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain two coordinates")
    for coordinate in value:
        _finite(coordinate, name)
    return float(value[0]), float(value[1])


def _validate_placements(payload):
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0" or payload.get("kind") != "court_projection_candidates":
        raise ValueError("expected schema1.0 court_projection_candidates")
    _text(payload.get("clip_id"), "clip_id")
    _finite(payload.get("fps"), "fps", 0)
    if payload["fps"] <= 0:
        raise ValueError("fps must be positive")
    _integer(payload.get("n_frames"), "n_frames")
    if payload.get("source") not in SOURCES or payload.get("frame_space") != "prediction":
        raise ValueError("placements need a declared source and prediction frame space")
    if payload.get("units") != {"image": "pixels", "court": "meters", "geometry_uncertainty": "centimeters"}:
        raise ValueError("placement units must be pixels, meters and centimeters")
    if payload.get("status") not in ("projected_candidates", "no_candidates", "unknown"):
        raise ValueError("invalid placement status")
    rows = payload.get("events")
    if not isinstance(rows, list):
        raise ValueError("placement events must be a list")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("placement event must be an object")
        _integer(row.get("event_index"), "event_index")
        if row["event_index"] != index:
            raise ValueError("placement event indices must match their original order")
        _finite(row.get("frame"), "event frame", 0)
        _finite(row.get("t_sec"), "event t_sec", 0)
        if row["frame"] > payload["n_frames"] - 1:
            raise ValueError("event frame exceeds placement frame count")
        if row.get("status") not in ("projected_candidate", "unknown"):
            raise ValueError("invalid candidate status")
        if row["status"] == "projected_candidate":
            contact, projection = row.get("contact"), row.get("projection")
            if not isinstance(contact, dict) or contact.get("status") != "estimated":
                raise ValueError("projected candidate needs an estimated contact pixel")
            if not isinstance(projection, dict) or projection.get("status") != "projected":
                raise ValueError("projected candidate needs a plane projection")
            _xy(contact.get("image_xy_px"), "estimated contact pixel")
            _xy(projection.get("court_xy_m"), "candidate court position")
    n_projected = sum(row["status"] == "projected_candidate" for row in rows)
    for field, expected in (("n_candidates", len(rows)), ("n_projected", n_projected),
                            ("n_unknown", len(rows) - n_projected)):
        _integer(payload.get(field), field)
        if payload[field] != expected:
            raise ValueError(f"{field} disagrees with candidate records")
    if not isinstance(payload.get("court"), dict) or not isinstance(payload["court"].get("provenance"), dict):
        raise ValueError("placements need court provenance")
    measurements = payload.get("measurements")
    if n_projected:
        if not isinstance(measurements, dict) or measurements.get("domain") not in ("real_video", "synthetic_render"):
            raise ValueError("projected candidates need measurement domain provenance")
        if payload["source"] == "synthetic" and measurements["domain"] != "synthetic_render":
            raise ValueError("synthetic positions cannot claim real-video domain")
    expected_status = ("projected_candidates" if n_projected else "unknown" if rows or payload.get("event_status") == "unknown"
                       else "no_candidates")
    if payload["status"] != expected_status:
        raise ValueError("placement status disagrees with candidate records")
    return rows


def _classify_region(region, boundaries):
    xmin, xmax, ymin, ymax = region.court_bounds_m
    padding = region.geometry_band_cm / 100.0
    xmin, xmax, ymin, ymax = xmin - padding, xmax + padding, ymin - padding, ymax + padding
    intervals = {}
    for name, boundary in boundaries.items():
        nx, ny = (float(value) for value in boundary["inside_normal"])
        px, py = (float(value) for value in boundary["p0"])
        lower = nx * (xmin if nx >= 0 else xmax) + ny * (ymin if ny >= 0 else ymax) - nx * px - ny * py
        upper = nx * (xmax if nx >= 0 else xmin) + ny * (ymax if ny >= 0 else ymin) - nx * px - ny * py
        lower = 0.0 if abs(lower) <= _NUMERIC_TOL_M else lower
        upper = 0.0 if abs(upper) <= _NUMERIC_TOL_M else upper
        intervals[name] = [100.0 * lower, 100.0 * upper]
    if all(lower >= 0 for lower, upper in intervals.values()):
        return "in", "entire_contact_region_inside_or_on_outer_edges", intervals
    if any(upper < 0 for lower, upper in intervals.values()):
        return "out", "entire_contact_region_beyond_an_outer_edge", intervals
    return "too_close_to_call", "contact_region_overlaps_inside_and_outside", intervals


def call_events(placements: dict, court: CourtContext, reviews: ContactReviews | None = None, *,
                k_sigma: float = 2.0) -> dict:
    """Decide only with confirmed contact and a declared complete error envelope.

    The image envelope covers tracking, bottom, timing and model-bias uncertainty.
    Its projected bbox is expanded by a conservative all-direction geometric band.
    Neither the envelope declaration nor k*sigma is a certified coverage probability.
    """
    _finite(k_sigma, "k_sigma", 0)
    if k_sigma <= 0:
        raise ValueError("k_sigma must be positive")
    k_sigma = float(k_sigma)
    rows = _validate_placements(placements)
    fingerprint = placement_fingerprint(placements)
    if court.clip_id != placements["clip_id"]:
        raise ValueError("court and placement clip IDs disagree")
    by_index = {}
    if reviews is not None:
        reviews.validate()
        if reviews.clip_id != placements["clip_id"]:
            raise ValueError("review and placement clip IDs disagree")
        if reviews.placement_fingerprint != fingerprint:
            raise ValueError("contact reviews refer to different placement candidates")
        if any(review.event_index >= len(rows) for review in reviews.reviews):
            raise ValueError("contact review refers to an absent event index")
        if placements["n_projected"] and reviews.domain != placements["measurements"]["domain"]:
            raise ValueError("review and placement domains disagree")
        by_index = {review.event_index: review for review in reviews.reviews}
    prior = placements["court"]["provenance"]
    same_calibration = all(
        isinstance(prior.get(key), str) and prior[key] == court.provenance.get(key)
        for key in ("result_sha256", "map_sha256"))
    boundaries = boundary_lines()
    decisions = []
    for row in rows:
        review = by_index.get(row["event_index"])
        decision = {
            "event_index": row["event_index"], "frame": float(row["frame"]), "t_sec": float(row["t_sec"]),
            "status": "unknown", "reason": None,
            "nominal_court_xy_m": row["projection"]["court_xy_m"] if row["status"] == "projected_candidate" else None,
            "contact_evidence": None if review is None else {
                "source": reviews.source, "domain": reviews.domain, **asdict(review)},
            "missing_errors": [], "region_projection": None, "boundary_intervals_cm": None,
        }
        if row["status"] != "projected_candidate":
            decision["reason"] = row.get("reason") or "candidate_not_projectable"
        elif not court.ready:
            decision["reason"] = court.reason or "court_unavailable"
        elif not same_calibration:
            decision["reason"] = "calibration_provenance_mismatch"
        elif review is None:
            decision["reason"] = "missing_contact_review"
        elif review.ground_contact != "confirmed":
            decision["reason"] = "not_ground_contact" if review.ground_contact == "rejected" else "ground_contact_uncertain"
        elif review.contact_region_px is None:
            decision["reason"] = "missing_non_geometry_bounds"
        else:
            missing = [component for component in REQUIRED_ERRORS if component not in review.covered_errors]
            decision["missing_errors"] = missing
            if missing:
                decision["reason"] = "incomplete_error_budget"
            else:
                u, v = row["contact"]["image_xy_px"]
                umin, vmin, umax, vmax = review.contact_region_px
                if not (umin <= u <= umax and vmin <= v <= vmax):
                    decision["reason"] = "contact_estimate_outside_reviewed_region"
                else:
                    region = court.project_region(review.contact_region_px, k_sigma=k_sigma)
                    decision["region_projection"] = asdict(region)
                    if region.status == "unknown":
                        decision["reason"] = region.reason
                    else:
                        decision["status"], decision["reason"], decision["boundary_intervals_cm"] = _classify_region(region, boundaries)
        decisions.append(decision)
    counts = {status: sum(row["status"] == status for row in decisions) for status in _STATUSES}
    n_called = counts["in"] + counts["out"]
    if decisions:
        status = "decided" if n_called else "abstained"
        reason = None if n_called else "no_definitive_line_calls"
    elif placements["status"] == "unknown":
        status, reason = "unknown", placements.get("reason") or "upstream_unknown"
    else:
        status, reason = "no_candidates", "no_event_candidates"
    return {
        "schema_version": "1.0", "kind": "singles_line_decisions", "clip_id": placements["clip_id"],
        "source": placements["source"], "frame_space": "prediction",
        "status": status, "reason": reason, "n_candidates": len(decisions), "n_called": n_called,
        "counts": counts, "placement_fingerprint": fingerprint,
        "review_source": None if reviews is None else reviews.source,
        "review_domain": None if reviews is None else reviews.domain,
        "contact_model": "point_contact", "k_sigma": k_sigma,
        "units": {"court": "meters", "boundary_intervals": "centimeters", "image_region": "pixels"},
        "court_provenance": court.provenance,
        "geometry_band_scope": "k times a conservative all-direction geometry sigma bound; not total error or calibrated 95% coverage",
        "error_envelope_scope": "Declared bounds must cover tracking, ball bottom, bounce timing and model bias; not inferred from fit residuals",
        "decision_scope": "Conditional point-contact decisions; rectangular overapproximation can conservatively refuse corner cases; not certified officiating",
        "events": decisions,
    }
