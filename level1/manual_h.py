from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import config_hash, git_commit, load_config, resolve_path
from .court_model import KEYPOINTS
from .homography import dlt_homography, invert_homography, reprojection_errors
from .io_schema import Level1Result

log = logging.getLogger(__name__)

ANNOTATION_SCHEMA = "corners-1.0"


# Converts the JSON point dict to integer keypoint IDs and drops skipped points
def parse_points(raw: dict[str, Any]) -> dict[int, tuple[float, float]]:
    pts = {}
    for k, v in raw.items():
        if v is None:
            continue
        kp = int(k)
        if not 1 <= kp <= 14:
            raise ValueError(f"keypoint id {kp} is out of range")
        pts[kp] = (float(v[0]), float(v[1]))
    return pts


# Reads an annotation file written by annotate_corners and checks its required fields
def load_annotation(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        ann = json.load(f)
    for key in ("clip_id", "points", "image_size"):
        if key not in ann:
            raise ValueError(f"{path} is missing the field {key}")
    return ann


# Manual homography in both directions with the keypoint IDs and clicked points used and their image reprojection errors
@dataclass
class ManualH:
    H_img2court: np.ndarray
    H_court2img: np.ndarray
    ids: list[int]
    residuals_px: np.ndarray
    points: dict[int, tuple[float, float]] = field(default_factory=dict)

    # Returns the RMS image reprojection error in pixels
    @property
    def rms_px(self) -> float:
        return float(np.sqrt(np.mean(self.residuals_px ** 2)))


# Lists problems with the four clicked doubles corners such as wrong order or a non convex shape
def check_corner_layout(points: dict[int, tuple[float, float]]) -> list[str]:
    if not all(k in points for k in (1, 2, 3, 4)):
        return []
    p = {k: np.asarray(points[k]) for k in (1, 2, 3, 4)}
    problems = []
    if p[1][0] >= p[2][0]:
        problems.append("far left corner 1 is not left of far right corner 2")
    if p[3][0] >= p[4][0]:
        problems.append("near left corner 3 is not left of near right corner 4")
    if max(p[1][1], p[2][1]) >= min(p[3][1], p[4][1]):
        problems.append("far corners 1 and 2 are not above near corners 3 and 4")
    quad = np.array([p[1], p[2], p[4], p[3]])
    cross = []
    for i in range(4):
        a, b = quad[(i + 1) % 4] - quad[i], quad[(i + 2) % 4] - quad[(i + 1) % 4]
        cross.append(a[0] * b[1] - a[1] * b[0])
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        problems.append("corner quadrilateral is not convex")
    return problems


# Computes H from all clicked keypoints by normalized DLT least squares
def compute_manual_H(points: dict[int, tuple[float, float]]) -> ManualH:
    ids = sorted(points)
    if len(ids) < 4:
        raise ValueError(f"need at least 4 clicked keypoints but got {len(ids)}")
    uv = np.array([points[i] for i in ids], dtype=np.float64)
    xy = KEYPOINTS[np.array(ids) - 1]
    H_img2court = dlt_homography(uv, xy)
    H_court2img = invert_homography(H_img2court)
    residuals = reprojection_errors(H_court2img, xy, uv)
    return ManualH(H_img2court, H_court2img, ids, residuals, {i: points[i] for i in ids})


# Builds a Level 1 result with source manual from one annotation
def build_manual_result(ann: dict[str, Any], cfg: dict[str, Any]) -> Level1Result:
    pts = parse_points(ann["points"])
    problems = check_corner_layout(pts)
    if problems:
        raise ValueError(f"{ann['clip_id']} has suspicious corner clicks since {' and '.join(problems)}")
    mh = compute_manual_H(pts)
    validation = {
        "reproj_rms_px": mh.rms_px if len(mh.ids) > 4 else None,
        "parallelism_deg": None,
        "aspect_error_pct": None,
        "vs_manual_cm": None,
    }
    return Level1Result(
        clip_id=ann["clip_id"],
        source="manual",
        status="ok",
        static_check=ann.get("static_check"),
        image_size=tuple(ann["image_size"]),
        H_img2court=mh.H_img2court,
        H_court2img=mh.H_court2img,
        H_img2court_manual=mh.H_img2court,
        keypoints_px={i: pts[i] for i in mh.ids},
        inlier_ids=mh.ids,
        validation=validation,
        config_hash=config_hash(cfg),
        git_commit=git_commit(),
    )


# Writes a result file for each annotation and returns the written paths and the failures
def export_all(files: list[Path], cfg: dict[str, Any]) -> tuple[list[Path], list[tuple[Path, str]]]:
    out_dir = resolve_path(cfg, "outputs_dir")
    written, failed = [], []
    for f in files:
        try:
            res = build_manual_result(load_annotation(f), cfg)
            written.append(res.save(out_dir / f"{res.clip_id}.json"))
        except (ValueError, KeyError) as e:
            failed.append((f, str(e)))
    return written, failed


# Per keypoint click spread across repeated annotations of one clip where sigma_px is the per axis std
def repeatability(annotations: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    ids = {a["clip_id"] for a in annotations}
    if len(ids) != 1:
        raise ValueError(f"repeatability needs annotations of one clip but got {len(ids)} clips")
    by_kp: dict[int, list[tuple[float, float]]] = {}
    for a in annotations:
        for k, uv in parse_points(a["points"]).items():
            by_kp.setdefault(k, []).append(uv)
    out = {}
    for k, pts in sorted(by_kp.items()):
        if len(pts) < 2:
            continue
        p = np.asarray(pts)
        var = p.var(axis=0, ddof=1)
        out[k] = {"n": len(p), "std_u": float(np.sqrt(var[0])), "std_v": float(np.sqrt(var[1])),
                  "sigma_px": float(np.sqrt(var.mean()))}
    return out


# Command line with export to write result files and repeat to print click repeatability
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turn manual annotations into reference homographies and result files")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write a result file for each annotation or for all of them if none are given")
    ex.add_argument("files", nargs="*", type=Path)
    rp = sub.add_parser("repeat", help="per keypoint click repeatability of one clip")
    rp.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)

    if args.cmd == "export":
        files = args.files or sorted(resolve_path(cfg, "annotations_dir").glob("*.json"))
        if not files:
            print("no annotation files found")
            return 1
        written, failed = export_all(files, cfg)
        print(f"wrote {len(written)} result files to {resolve_path(cfg, 'outputs_dir')}")
        for f, err in failed:
            print(f"failed {f}  {err}")
        return 1 if failed else 0

    stats = repeatability([load_annotation(f) for f in args.files])
    print(f"{'kp':>3} {'n':>3} {'std_u':>7} {'std_v':>7} {'sigma':>7}  px")
    for k, s in stats.items():
        print(f"{k:>3} {s['n']:>3} {s['std_u']:7.2f} {s['std_v']:7.2f} {s['sigma_px']:7.2f}")
    if stats:
        print(f"mean sigma_px {np.mean([s['sigma_px'] for s in stats.values()]):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
