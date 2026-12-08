"""Conditional ground-plane projection using a paired Level1 calibration and map."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from level1.api import image_to_court, load_level1, position_sigma_cm
from level1.court_model import BOUNDARY_NAMES
from level1.io_schema import Level1Result
from level1.uncertainty import UncertaintyMap


@dataclass(frozen=True)
class GroundProjection:
    status: str
    reason: str | None
    image_xy_px: tuple[float, float] | None
    court_xy_m: tuple[float, float] | None
    geometry_sigma_perp_cm: float | None
    geometry_band_2sigma_cm: float | None
    court_source: str | None


@dataclass(frozen=True)
class CourtRegionProjection:
    status: str
    reason: str | None
    image_region_px: tuple[float, float, float, float]
    court_bounds_m: tuple[float, float, float, float] | None
    geometry_sigma_bound_cm: float | None
    geometry_band_cm: float | None
    court_source: str | None


@dataclass(frozen=True)
class CourtContext:
    clip_id: str
    image_size: tuple[int, int] | None = None
    source: str | None = None
    reason: str | None = "calibration unavailable"
    bounds_m: tuple[float, float, float, float] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    _result: Level1Result | None = field(default=None, repr=False, compare=False)

    @property
    def ready(self) -> bool:
        return self.reason is None and self._result is not None

    def project(self, pixel_xy) -> GroundProjection:
        pixel = _point(pixel_xy, "pixel_xy")

        def unknown(reason: str) -> GroundProjection:
            return GroundProjection("unknown", reason, pixel, None, None, None, self.source)

        if not self.ready:
            return unknown(self.reason or "calibration unavailable")
        if self.image_size is not None:
            width, height = self.image_size
            if not (0 <= pixel[0] <= width - 1 and 0 <= pixel[1] <= height - 1):
                return unknown("point is outside image pixel bounds")
        h = self._result.H_img2court
        homogeneous = np.array((pixel[0], pixel[1], 1.0))
        with np.errstate(over="ignore", invalid="ignore"):
            denominator = float(h[2] @ homogeneous)
            magnitude = float(np.abs(h[2]) @ np.abs(homogeneous))
        if not math.isfinite(denominator) or abs(denominator) <= 1e-12 * magnitude:
            return unknown("point is on or too near the homography horizon")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            xy = image_to_court(np.asarray(pixel), h)[0]
        if not np.isfinite(xy).all():
            return unknown("projection is not finite")
        xmin, xmax, ymin, ymax = self.bounds_m
        if not (xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax):
            return unknown("projected point is outside uncertainty grid coverage; no clamping")
        sigma = float(position_sigma_cm(xy, self._result)[0])
        band = 2.0 * sigma
        if not math.isfinite(sigma) or sigma < 0 or not math.isfinite(band):
            return unknown("geometry uncertainty is not finite and nonnegative")
        return GroundProjection("projected", None, pixel, (float(xy[0]), float(xy[1])),
                                sigma, band, self.source)

    def project_region(self, image_region_px, *, k_sigma=2.0) -> CourtRegionProjection:
        """Conservatively bound a closed image rectangle and geometry-only error.

        The total-position sigma bounds every directional sigma over all grid
        cells touching the court bbox. This is not calibrated joint/95% coverage
        or total-contact uncertainty; k_sigma only scales this geometry bound.
        """
        region = _region(image_region_px)
        k_sigma = _nonnegative_scalar(k_sigma, "k_sigma")
        if k_sigma == 0:
            raise ValueError("k_sigma must be positive")

        def unknown(reason: str) -> CourtRegionProjection:
            return CourtRegionProjection("unknown", reason, region, None, None, None, self.source)

        if not self.ready:
            return unknown(self.reason or "calibration unavailable")
        umap = getattr(self._result, "unc_map", None)
        if umap is None or self.image_size is None:
            return unknown("calibration image bounds or uncertainty map unavailable")
        umin, vmin, umax, vmax = region
        width, height = self.image_size
        if not (0 <= umin <= umax <= width - 1 and 0 <= vmin <= vmax <= height - 1):
            return unknown("region is outside image pixel bounds")
        corners = np.array(((umin, vmin), (umax, vmin), (umax, vmax), (umin, vmax)))
        h = self._result.H_img2court
        with np.errstate(over="ignore", invalid="ignore"):
            denominators = corners @ h[2, :2] + h[2, 2]
            magnitudes = corners @ np.abs(h[2, :2]) + abs(h[2, 2])
        if (not np.isfinite(denominators).all() or not np.isfinite(magnitudes).all()
                or np.any(np.abs(denominators) <= 1e-12 * magnitudes)):
            return unknown("region is on or too near the homography horizon")
        if np.any(denominators > 0) and np.any(denominators < 0):
            return unknown("region crosses the homography horizon")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            xy = image_to_court(corners, h)
        if not np.isfinite(xy).all():
            return unknown("projection is not finite")
        xmin, ymin = xy.min(axis=0)
        xmax, ymax = xy.max(axis=0)
        if not (umap.xs[0] <= xmin <= xmax <= umap.xs[-1]
                and umap.ys[0] <= ymin <= ymax <= umap.ys[-1]):
            return unknown("projected region is outside uncertainty grid coverage; no clamping")

        # Include both neighboring cells at exact grid lines (closed extrema).
        # The selected arrays remain views of the already-loaded Level1 map.
        xstart = max(0, int(np.searchsorted(umap.xs, xmin, side="left")) - 1)
        xstop = min(umap.xs.size, int(np.searchsorted(umap.xs, xmax, side="right")) + 1)
        ystart = max(0, int(np.searchsorted(umap.ys, ymin, side="left")) - 1)
        ystop = min(umap.ys.size, int(np.searchsorted(umap.ys, ymax, side="right")) + 1)
        total = umap.total_cm[ystart:ystop, xstart:xstop]
        perp = umap.perp_cm[ystart:ystop, xstart:xstop]
        if np.any((total < perp) & ~np.isclose(total, perp, rtol=1e-12, atol=1e-12)):
            return unknown("total geometry uncertainty is smaller than perpendicular uncertainty")
        sigma = float(np.max(total))
        band = k_sigma * sigma
        if not math.isfinite(sigma) or sigma < 0 or not math.isfinite(band):
            return unknown("geometry uncertainty is not finite and nonnegative")
        return CourtRegionProjection(
            "projected", None, region, (float(xmin), float(xmax), float(ymin), float(ymax)),
            sigma, band, self.source,
        )


def _region(value) -> tuple[float, float, float, float]:
    message = "image_region_px must contain four finite numbers ordered (umin, vmin, umax, vmax)"
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(message)
    array = np.asarray(value)
    if (array.shape != (4,) or array.dtype.kind not in "iuf" or not np.isfinite(array).all()
            or any(isinstance(item, (bool, np.bool_)) for item in value)):
        raise ValueError(message)
    region = tuple(float(item) for item in array)
    if (not all(math.isfinite(item) for item in region)
            or region[0] > region[2] or region[1] > region[3]):
        raise ValueError(message)
    return region


def _point(value, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"{name} must contain two finite numbers")
    array = np.asarray(value)
    if array.shape != (2,) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain two finite numbers")
    if any(isinstance(item, (bool, np.bool_)) for item in value):
        raise ValueError(f"{name} must contain two finite numbers")
    return float(array[0]), float(array[1])


def _image_size(value) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("image_size must contain two positive integers")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in value):
        raise ValueError("image_size must contain two positive integers")
    return value[0], value[1]


def _nonnegative_scalar(value, name: str) -> float:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    scalar = float(array)
    if not math.isfinite(scalar) or scalar < 0:
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    return scalar


def _matrix(value, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"missing {name}")
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    scale = float(np.max(np.abs(matrix)))
    if scale == 0:
        raise ValueError(f"{name} is singular")
    matrix = matrix / scale
    sign, logdet = np.linalg.slogdet(matrix)
    if sign == 0 or not math.isfinite(float(logdet)):
        raise ValueError(f"{name} is singular")
    return matrix


def _same_homography(first: np.ndarray, second: np.ndarray) -> bool:
    # Both matrices have unit max magnitude, but their homogeneous signs may differ.
    return bool(np.allclose(first, second, rtol=1e-8, atol=1e-10)
                or np.allclose(first, -second, rtol=1e-8, atol=1e-10))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_map(path: Path, metadata: dict) -> UncertaintyMap:
    # Inspect the scalars before Level1's permissive integer conversion can truncate them.
    fields = ("sigma_px", "xs", "ys", "total_cm", "perp_cm", "boundary_xy",
              "boundary_line", "boundary_total_cm", "boundary_perp_cm", "n_samples")
    with np.load(path, allow_pickle=False) as archive:
        values = {name: archive[name] for name in fields}
        if "boundary_names" in archive and not np.array_equal(archive["boundary_names"], BOUNDARY_NAMES):
            raise ValueError("uncertainty boundary names do not match Level1")
    sigma = _nonnegative_scalar(values["sigma_px"], "map sigma_px")
    declared_sigma = _nonnegative_scalar(metadata.get("sigma_px_used"), "metadata sigma_px_used")
    if not math.isclose(sigma, declared_sigma, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("uncertainty map sigma_px does not match metadata sigma_px_used")
    samples = _nonnegative_scalar(values["n_samples"], "map n_samples")
    if not samples.is_integer() or samples < 2:
        raise ValueError("uncertainty map requires at least two Monte Carlo samples")
    for name in ("xs", "ys"):
        axis = values[name]
        if (axis.ndim != 1 or axis.size < 2 or axis.dtype.kind not in "iuf"
                or not np.isfinite(axis).all() or not np.all(axis[1:] > axis[:-1])):
            raise ValueError(f"uncertainty {name} must be a finite strictly increasing grid axis")
    shape = (values["ys"].size, values["xs"].size)
    boundary = values["boundary_xy"]
    if (boundary.ndim != 2 or boundary.shape[1] != 2 or boundary.dtype.kind not in "iuf"
            or not np.isfinite(boundary).all()):
        raise ValueError("uncertainty boundary_xy must be a finite N by 2 array")
    count = len(boundary)
    ids = values["boundary_line"]
    if (ids.shape != (count,) or ids.dtype.kind not in "iu"
            or not np.array_equal(np.unique(ids), np.arange(len(BOUNDARY_NAMES)))):
        raise ValueError("uncertainty boundary IDs must cover exactly the four Level1 boundary lines")
    for name, expected in (("total_cm", shape), ("perp_cm", shape),
                           ("boundary_total_cm", (count,)), ("boundary_perp_cm", (count,))):
        array = values[name]
        if (array.shape != expected or array.dtype.kind not in "iuf"
                or not np.isfinite(array).all() or np.any(array < 0)):
            raise ValueError(f"uncertainty {name} must have shape {expected} and finite nonnegative values")
    values["sigma_px"] = sigma
    values["n_samples"] = int(samples)
    return UncertaintyMap(**values)


def _load_candidate(path: Path, expected_clip_id: str, expected_size, *, manual_only: bool,
                    reject_auto_reason: str | None, diagnostic: dict) -> Level1Result:
    diagnostic["result_sha256"] = _sha256(path)
    with path.open() as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise ValueError("Level1 result must be a JSON object")
    if not isinstance(raw.get("clip_id"), str) or raw["clip_id"] != expected_clip_id:
        raise ValueError("calibration clip_id does not match expected_clip_id")
    size = _image_size(raw.get("image_size"))
    diagnostic["image_size"] = list(size)
    if expected_size is not None and size != expected_size:
        raise ValueError("calibration image_size does not match expected image dimensions")
    result = load_level1(path)
    diagnostic.update(source=result.source, status=result.status)
    if manual_only and result.source != "manual":
        raise ValueError("manual_path must contain a source=manual Level1 result")
    if result.source == "auto":
        rejection = reject_auto_reason or (f"automatic calibration status is {result.status}" if result.status != "ok" else None)
        if rejection is not None:
            if result.H_img2court_manual is not None:
                rejection += "; embedded manual H has no separately paired manual uncertainty map"
            raise ValueError(rejection)
    forward = _matrix(result.H_img2court, "H_img2court")
    inverse = _matrix(result.H_court2img, "H_court2img")
    for product in (forward @ inverse, inverse @ forward):
        scale = float(np.trace(product) / 3)
        if scale == 0 or not np.allclose(product / scale, np.eye(3), rtol=1e-7, atol=1e-9):
            raise ValueError("forward and inverse homographies are inconsistent")
    if result.source == "manual" and result.H_img2court_manual is not None:
        manual = _matrix(result.H_img2court_manual, "H_img2court_manual")
        if not _same_homography(forward, manual):
            raise ValueError("manual homography does not match active H_img2court; map pairing is untrusted")
    metadata = result.uncertainty
    if not isinstance(metadata, dict) or not isinstance(metadata.get("map_file"), str) or not metadata["map_file"]:
        raise ValueError("missing uncertainty map_file metadata")
    relative = Path(metadata["map_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("uncertainty map_file must be relative to the Level1 result directory")
    map_path = (path.parent / relative).resolve()
    diagnostic["map_path"] = str(map_path)
    diagnostic["map_sha256"] = _sha256(map_path)
    result.unc_map = _load_map(map_path, metadata)
    result.H_img2court, result.H_court2img = forward, inverse
    diagnostic.update(sigma_px_used=result.unc_map.sigma_px, n_samples=result.unc_map.n_samples)
    return result


def load_court_context(path, *, expected_clip_id: str,
                       expected_image_size: tuple[int, int] | None = None,
                       manual_path=None, reject_auto_reason: str | None = None) -> CourtContext:
    """Select a usable calibration without borrowing another homography's covariance."""
    if not isinstance(expected_clip_id, str) or not expected_clip_id.strip():
        raise ValueError("expected_clip_id must be a nonempty string")
    size = None if expected_image_size is None else _image_size(expected_image_size)
    if reject_auto_reason is not None and (not isinstance(reject_auto_reason, str) or not reject_auto_reason.strip()):
        raise ValueError("reject_auto_reason must be a nonempty string or None")
    provenance = {
        "attempts": [], "reject_auto_reason": reject_auto_reason,
        "uncertainty_scope": "geometry-only perpendicular 1-sigma and 2-sigma band, not total contact uncertainty or a 95% interval",
        "map_pairing": "Level1 result metadata and sigma consistency; no cryptographic binding of map to homography",
    }
    for candidate, manual_only in ((path, False), (manual_path, True)):
        if candidate is None:
            continue
        candidate = Path(candidate).resolve()
        diagnostic = {"result_path": str(candidate)}
        provenance["attempts"].append(diagnostic)
        try:
            result = _load_candidate(candidate, expected_clip_id, size, manual_only=manual_only,
                                     reject_auto_reason=reject_auto_reason, diagnostic=diagnostic)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, EOFError, BadZipFile) as exc:
            diagnostic["reason"] = f"unusable calibration: {exc}"
            if size is None and "image_size" in diagnostic:
                size = tuple(diagnostic["image_size"])
            continue
        diagnostic["reason"] = None
        for key in ("result_path", "result_sha256", "map_path", "map_sha256"):
            provenance[key] = diagnostic[key]
        umap = result.unc_map
        bounds = (float(umap.xs[0]), float(umap.xs[-1]), float(umap.ys[0]), float(umap.ys[-1]))
        return CourtContext(expected_clip_id, result.image_size, result.source, None, bounds, provenance, result)
    reasons = [attempt["reason"] for attempt in provenance["attempts"]]
    return CourtContext(expected_clip_id, size, reason="; ".join(reasons) or "missing calibration result", provenance=provenance)


def check_ground_points(context: CourtContext, points: list[dict]) -> dict:
    """Compare independent ground annotations; this is not an accuracy certificate."""
    if not isinstance(points, list):
        raise ValueError("ground points must be a list")
    rows, errors = [], []
    for point in points:
        if not isinstance(point, dict) or not all(key in point for key in ("id", "image_xy_px", "court_xy_m")):
            raise ValueError("each ground point requires id, image_xy_px and court_xy_m")
        identifier = point["id"]
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
            raise ValueError("ground point id must be a string or integer")
        pixel = _point(point["image_xy_px"], "image_xy_px")
        expected = _point(point["court_xy_m"], "court_xy_m")
        projection = context.project(pixel)
        error = None
        if projection.status == "projected":
            error = 100.0 * math.hypot(projection.court_xy_m[0] - expected[0], projection.court_xy_m[1] - expected[1])
            if not math.isfinite(error):
                raise ValueError("ground reference error is not finite")
            errors.append(error)
        rows.append({"id": identifier, "status": "checked" if error is not None else "unknown",
                     "reason": projection.reason, "expected_court_xy_m": expected,
                     "projected_court_xy_m": projection.court_xy_m, "error_cm": error})
    return {"status": "checked" if errors else "unknown",
            "reason": None if errors else (context.reason or "no valid ground reference projections"),
            "n_total": len(points), "n_valid": len(errors),
            "mean_error_cm": math.fsum(error / len(errors) for error in errors) if errors else None,
            "max_error_cm": max(errors) if errors else None, "points": rows}
