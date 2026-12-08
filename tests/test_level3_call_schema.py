from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from fractions import Fraction
from pathlib import Path

import pytest

from level3.call_schema import ContactReview, ContactReviews, REQUIRED_ERRORS, placement_fingerprint


def _placements():
    return {
        "clip_id": "synthetic-court", "schema_version": "1.0",
        "kind": "court_projection_candidates", "source": "synthetic",
        "events": [{"event_index": 0, "frame": 4.5, "t_sec": 0.15,
                    "contact": {"image_xy_px": [40.0, 54.0], "radius_y_px": 4.0}}],
        "court": {"provenance": {"homography": {"sha256": "a" * 64},
                                   "uncertainty_map": {"sha256": "b" * 64}}},
        "inputs": {"prediction": {"sha256": "c" * 64}},
    }


def _review(**changes):
    fields = dict(event_index=0, ground_contact="confirmed",
                  contact_region_px=(39.0, 53.0, 41.0, 55.0),
                  covered_errors=REQUIRED_ERRORS,
                  basis="Synthetic contact extrema and deterministic error envelope")
    return ContactReview(**{**fields, **changes})


def _reviews(*reviews, **changes):
    fields = dict(clip_id="synthetic-court", placement_fingerprint=placement_fingerprint(_placements()),
                  source="synthetic_ground_truth", domain="synthetic_render", reviews=reviews)
    return ContactReviews(**{**fields, **changes})


def _write_payload(tmp_path, payload):
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("source,domain", [("manual_review", "real_video"),
                                          ("manual_review", "synthetic_render"),
                                          ("synthetic_ground_truth", "synthetic_render")])
def test_load_preserves_evidence_and_declared_source_domain(tmp_path, source, domain):
    expected = _reviews(_review(), source=source, domain=domain)
    restored = ContactReviews.load(_write_payload(tmp_path, asdict(expected)))
    restored.validate()
    assert restored == expected
    assert restored.reviews[0].contact_region_px == (39.0, 53.0, 41.0, 55.0)
    assert restored.reviews[0].covered_errors == REQUIRED_ERRORS


def test_synthetic_ground_truth_cannot_claim_real_video_in_memory_or_on_disk(tmp_path):
    with pytest.raises(ValueError, match="real_video"):
        _reviews(_review(), domain="real_video")
    payload = asdict(_reviews(_review()))
    payload["domain"] = "real_video"
    with pytest.raises(ValueError, match="real_video"):
        ContactReviews.load(_write_payload(tmp_path, payload))


@pytest.mark.parametrize("region,components", [(None, ()), (None, REQUIRED_ERRORS),
                                               ((40, 54, 40, 54), ()),
                                               ((39, 53, 41, 55), ("tracking", "ball_bottom"))])
def test_confirmed_but_incomplete_evidence_loads_without_inventing_bounds(tmp_path, region, components):
    expected = _reviews(_review(contact_region_px=region, covered_errors=components))
    restored = ContactReviews.load(_write_payload(tmp_path, asdict(expected)))
    row = restored.reviews[0]
    assert row.ground_contact == "confirmed"
    assert row.contact_region_px == region
    assert row.covered_errors == components
    assert set(row.covered_errors) != set(REQUIRED_ERRORS) or row.contact_region_px is None


def test_empty_review_collection_remains_empty(tmp_path):
    restored = ContactReviews.load(_write_payload(tmp_path, asdict(_reviews())))
    assert restored.reviews == ()


@pytest.mark.parametrize("state", ["uncertain", "rejected"])
def test_nonconfirmed_contact_is_preserved_even_with_complete_bounds(tmp_path, state):
    restored = ContactReviews.load(_write_payload(tmp_path, asdict(_reviews(_review(ground_contact=state)))))
    assert restored.reviews[0].ground_contact == state


@pytest.mark.parametrize("region", [(-10, -20, -10, -20), (0, 2, 0, 5), (1, 2, 5, 2)])
def test_schema_accepts_ordered_zero_extents_and_negative_pixels(region):
    assert _review(contact_region_px=region).contact_region_px == tuple(float(v) for v in region)


def test_input_collections_are_detached_and_normalized_to_immutable_native_types():
    region = [Fraction(1, 2), 2, Fraction(5, 2), 3]
    components = list(REQUIRED_ERRORS)
    row = _review(contact_region_px=region, covered_errors=components)
    rows = [row]
    evidence = _reviews(reviews=rows)
    region[0] = 100
    components.clear()
    rows.clear()
    assert evidence.reviews == (row,)
    assert row.contact_region_px == (0.5, 2.0, 2.5, 3.0)
    assert all(type(v) is float for v in row.contact_region_px)
    assert type(row.event_index) is int
    assert row.covered_errors == REQUIRED_ERRORS
    with pytest.raises(FrozenInstanceError):
        row.ground_contact = "confirmed"
    with pytest.raises(FrozenInstanceError):
        evidence.domain = "real_video"
    json.dumps(asdict(evidence), allow_nan=False)


@pytest.mark.parametrize("field,value", [
    ("event_index", True), ("event_index", -1), ("event_index", 0.0),
    ("event_index", "0"), ("event_index", None),
    ("ground_contact", "assumed"), ("ground_contact", True), ("ground_contact", []),
    ("basis", ""), ("basis", " \n\t"), ("basis", None), ("basis", 1),
    ("covered_errors", None), ("covered_errors", "tracking"),
    ("covered_errors", {"tracking"}), ("covered_errors", ["tracking", "tracking"]),
    ("covered_errors", ["geometry"]), ("covered_errors", [True]),
    ("covered_errors", [[]]),
    ("contact_region_px", []), ("contact_region_px", [1, 2, 3]),
    ("contact_region_px", [1, 2, 3, 4, 5]), ("contact_region_px", "1234"),
    ("contact_region_px", {"umin": 1, "vmin": 2, "umax": 3, "vmax": 4}),
    ("contact_region_px", [2, 0, 1, 1]), ("contact_region_px", [0, 2, 1, 1]),
    ("contact_region_px", [False, 0, 1, 1]), ("contact_region_px", [0, "0", 1, 1]),
    ("contact_region_px", [0, 0, float("inf"), 1]),
    ("contact_region_px", [0, float("nan"), 1, 1]),
    ("contact_region_px", [float("-inf"), 0, 1, 1]),
    ("contact_region_px", [0, 0, 10 ** 400, 1]),
])
def test_malformed_contact_evidence_is_rejected(field, value):
    with pytest.raises(ValueError):
        _review(**{field: value})


@pytest.mark.parametrize("field,value", [
    ("clip_id", ""), ("clip_id", " \n"), ("clip_id", False),
    ("placement_fingerprint", "a" * 63), ("placement_fingerprint", "a" * 65),
    ("placement_fingerprint", "A" * 64), ("placement_fingerprint", "g" * 64),
    ("placement_fingerprint", "a" * 64 + "\n"), ("placement_fingerprint", 0),
    ("source", "ground_truth"), ("source", True), ("source", []),
    ("domain", "video"), ("domain", None), ("domain", []),
    ("schema_version", "2.0"), ("schema_version", 1.0),
    ("contact_model", "ball_disk"), ("contact_model", None),
    ("reviews", None), ("reviews", {}), ("reviews", [asdict(_review())]),
])
def test_invalid_review_collection_metadata_is_rejected(field, value):
    with pytest.raises(ValueError):
        _reviews(_review(), **{field: value})


def test_duplicate_event_indices_fail_but_sparse_unordered_reviews_are_valid():
    with pytest.raises(ValueError, match="unique"):
        _reviews(_review(), _review(basis="A second measurement of the same candidate"))
    assert tuple(row.event_index for row in _reviews(_review(event_index=8), _review()).reviews) == (8, 0)


@pytest.mark.parametrize("field", ["clip_id", "placement_fingerprint", "source", "domain", "reviews",
                                  "schema_version", "contact_model"])
def test_review_files_require_explicit_identity_and_model_metadata(tmp_path, field):
    payload = asdict(_reviews(_review()))
    del payload[field]
    with pytest.raises(ValueError):
        ContactReviews.load(_write_payload(tmp_path, payload))


@pytest.mark.parametrize("field", ["event_index", "ground_contact", "contact_region_px", "covered_errors", "basis"])
def test_missing_contact_fields_are_not_implicitly_complete_evidence(tmp_path, field):
    payload = asdict(_reviews(_review()))
    del payload["reviews"][0][field]
    with pytest.raises(ValueError):
        ContactReviews.load(_write_payload(tmp_path, payload))


@pytest.mark.parametrize("mutation", ["extra_metadata", "extra_review_field", "nonobject_review",
                                     "nonarray_reviews", "null_reviews", "duplicate_event",
                                     "duplicate_component", "unknown_component", "boolean_coordinate"])
def test_loader_rejects_malformed_or_ambiguous_rows(tmp_path, mutation):
    payload = json.loads(json.dumps(asdict(_reviews(_review()))))
    if mutation == "extra_metadata":
        payload["assume_complete"] = True
    elif mutation == "extra_review_field":
        payload["reviews"][0]["zero_error"] = True
    elif mutation == "nonobject_review":
        payload["reviews"] = [None]
    elif mutation == "nonarray_reviews":
        payload["reviews"] = {}
    elif mutation == "null_reviews":
        payload["reviews"] = None
    elif mutation == "duplicate_event":
        payload["reviews"].append(deepcopy(payload["reviews"][0]))
    elif mutation == "duplicate_component":
        payload["reviews"][0]["covered_errors"].append("tracking")
    elif mutation == "unknown_component":
        payload["reviews"][0]["covered_errors"].append("geometry")
    elif mutation == "boolean_coordinate":
        payload["reviews"][0]["contact_region_px"][0] = True
    with pytest.raises(ValueError):
        ContactReviews.load(_write_payload(tmp_path, payload))


@pytest.mark.parametrize("text", ["{", "[]", "null", "42", '{"schema_version":"1.0","schema_version":"1.0"}'])
def test_invalid_json_roots_and_duplicate_fields_are_rejected(tmp_path, text):
    path = tmp_path / "reviews.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        ContactReviews.load(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_loader_rejects_nonfinite_contact_regions(tmp_path, constant):
    payload = asdict(_reviews(_review(contact_region_px=(0, 0, 1, 1))))
    text = json.dumps(payload).replace('"contact_region_px": [0.0, 0.0, 1.0, 1.0]',
                                       f'"contact_region_px": [0.0, 0.0, {constant}, 1.0]')
    path = tmp_path / "reviews.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        ContactReviews.load(path)


def test_duplicate_nested_json_field_cannot_replace_contact_state(tmp_path):
    text = json.dumps(asdict(_reviews(_review())))
    text = text.replace('"ground_contact": "confirmed"',
                        '"ground_contact": "rejected", "ground_contact": "confirmed"')
    path = tmp_path / "reviews.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        ContactReviews.load(path)


def test_fingerprint_uses_exact_canonical_json_and_ignores_layout():
    payload = {"z": [1, 2.5, None], "a": "court-é"}
    canonical = '{"a":"court-\\u00e9","z":[1,2.5,null]}'
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert placement_fingerprint(payload) == expected
    assert placement_fingerprint({"a": "court-é", "z": [1, 2.5, None]}) == expected
    assert placement_fingerprint(json.loads(json.dumps(payload, indent=4, ensure_ascii=False))) == expected


@pytest.mark.parametrize("path,value", [
    (("clip_id",), "different-clip"),
    (("events", 0, "event_index"), 1),
    (("events", 0, "frame"), 4.6),
    (("events", 0, "t_sec"), 0.16),
    (("events", 0, "contact", "image_xy_px", 1), 54.1),
    (("events", 0, "contact", "radius_y_px"), 4.1),
    (("court", "provenance", "homography", "sha256"), "d" * 64),
    (("court", "provenance", "uncertainty_map", "sha256"), "e" * 64),
    (("inputs", "prediction", "sha256"), "f" * 64),
])
def test_fingerprint_binds_contact_timing_calibration_and_input_provenance(path, value):
    original = _placements()
    mutated = deepcopy(original)
    parent = mutated
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    assert placement_fingerprint(mutated) != placement_fingerprint(original)


def test_fingerprint_accepts_native_tuple_coordinates_from_placement_dataclasses():
    payload = _placements()
    payload["events"][0]["contact"]["image_xy_px"] = (40.0, 54.0)
    assert placement_fingerprint(payload) == placement_fingerprint(json.loads(json.dumps(payload)))


@pytest.mark.parametrize("payload", [None, [], "{}", True, {"bad": float("nan")},
                                     {"nested": [float("inf")]}, {"bad": {1, 2}},
                                     {"bad": Path("candidate.json")}, {"bad": b"bytes"},
                                     {"bad": complex(1, 2)}])
def test_fingerprint_rejects_nonobjects_nonfinite_and_nonserializable_payloads(payload):
    with pytest.raises(ValueError):
        placement_fingerprint(payload)


def test_fingerprint_rejects_circular_payloads():
    payload = {}
    payload["self"] = payload
    with pytest.raises(ValueError):
        placement_fingerprint(payload)


def test_missing_review_file_is_not_replaced_with_fabricated_evidence(tmp_path):
    with pytest.raises(FileNotFoundError):
        ContactReviews.load(tmp_path / "absent.json")
