from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .io_schema import _finite, _integer, _reject_constant, _text


# model_bias includes the point-contact approximation and unmodeled systematic
# projection effects, not the calibration keypoint-noise Monte Carlo term.
REQUIRED_ERRORS = ("tracking", "ball_bottom", "bounce_time", "model_bias")


@dataclass(frozen=True)
class ContactReview:
    """Declared contact evidence; missing bounds or error coverage stay missing."""

    event_index: int
    ground_contact: str
    contact_region_px: tuple[float, float, float, float] | None
    covered_errors: tuple[str, ...]
    basis: str

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "event_index", int(self.event_index))
        if self.contact_region_px is not None:
            object.__setattr__(self, "contact_region_px",
                               tuple(float(value) for value in self.contact_region_px))
        object.__setattr__(self, "covered_errors", tuple(self.covered_errors))

    def _validate(self) -> None:
        _integer(self.event_index, "event_index")
        if not isinstance(self.ground_contact, str) or self.ground_contact not in (
                "confirmed", "uncertain", "rejected"):
            raise ValueError("ground_contact must be confirmed, uncertain or rejected")
        if self.contact_region_px is not None:
            if not isinstance(self.contact_region_px, (tuple, list)) or len(self.contact_region_px) != 4:
                raise ValueError("contact_region_px must contain four coordinates or be null")
            for value in self.contact_region_px:
                try:
                    _finite(value, "contact_region_px")
                except OverflowError as exc:
                    raise ValueError("contact_region_px must be finite") from exc
            umin, vmin, umax, vmax = self.contact_region_px
            if umin > umax or vmin > vmax:
                raise ValueError("contact_region_px extrema must be ordered")
        if not isinstance(self.covered_errors, (tuple, list)):
            raise ValueError("covered_errors must be a sequence of error components")
        seen = set()
        for component in self.covered_errors:
            if not isinstance(component, str) or component not in REQUIRED_ERRORS:
                raise ValueError("covered_errors contains an unsupported error component")
            if component in seen:
                raise ValueError("covered_errors must not contain duplicate components")
            seen.add(component)
        _text(self.basis, "basis")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    """Reject ambiguous JSON objects rather than silently keep the last field."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate review JSON field {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class ContactReviews:
    clip_id: str
    placement_fingerprint: str
    source: str
    domain: str
    reviews: tuple[ContactReview, ...]
    schema_version: str = "1.0"
    contact_model: str = "point_contact"

    def __post_init__(self) -> None:
        self.validate()
        object.__setattr__(self, "reviews", tuple(self.reviews))

    def validate(self) -> None:
        _text(self.clip_id, "clip_id")
        if not isinstance(self.placement_fingerprint, str) or re.fullmatch(
                r"[0-9a-f]{64}", self.placement_fingerprint) is None:
            raise ValueError("placement_fingerprint must be a lowercase 64-hex string")
        if not isinstance(self.source, str) or self.source not in (
                "manual_review", "synthetic_ground_truth"):
            raise ValueError("source must be manual_review or synthetic_ground_truth")
        if not isinstance(self.domain, str) or self.domain not in ("real_video", "synthetic_render"):
            raise ValueError("domain must be real_video or synthetic_render")
        if self.source == "synthetic_ground_truth" and self.domain != "synthetic_render":
            raise ValueError("synthetic_ground_truth cannot claim real_video")
        if not isinstance(self.schema_version, str) or self.schema_version != "1.0":
            raise ValueError("unsupported contact review schema_version")
        if not isinstance(self.contact_model, str) or self.contact_model != "point_contact":
            raise ValueError("contact_model must be point_contact")
        if not isinstance(self.reviews, (tuple, list)):
            raise ValueError("reviews must be a sequence of ContactReview")
        seen = set()
        for review in self.reviews:
            if not isinstance(review, ContactReview):
                raise ValueError("reviews must contain ContactReview values")
            review._validate()
            if review.event_index in seen:
                raise ValueError("reviews must have unique event_index values")
            seen.add(review.event_index)

    @classmethod
    def load(cls, path: str | Path) -> ContactReviews:
        payload = json.loads(Path(path).read_text(encoding="utf-8"),
                             parse_constant=_reject_constant, object_pairs_hook=_unique_fields)
        required = {"clip_id", "placement_fingerprint", "source", "domain", "reviews",
                    "schema_version", "contact_model"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("review JSON must contain exactly the required metadata fields")
        rows = payload["reviews"]
        if not isinstance(rows, list):
            raise ValueError("reviews must be a JSON array")
        review_keys = {"event_index", "ground_contact", "contact_region_px", "covered_errors", "basis"}
        for row in rows:
            if not isinstance(row, dict) or set(row) != review_keys:
                raise ValueError("each review must contain exactly the required review fields")
        return cls(**{**payload, "reviews": tuple(ContactReview(**row) for row in rows)})


def placement_fingerprint(payload: dict) -> str:
    """Bind evidence to the full candidate payload, independent of JSON layout."""
    if not isinstance(payload, dict):
        raise ValueError("placement payload must be a dict")
    try:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid placement payload: {exc}") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
