from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .background import compute_background
from .config import config_hash, get, git_commit, load_config, resolve_path
from .court_model import KEYPOINTS, CourtModel
from .io_schema import Level1Result
from .keypoints import Keypoint, candidate_keypoints, draw_keypoints
from .line_detect import Line, detect_lines, draw_lines
from .line_mask import LineMask, compute_line_mask, mask_debug_image
from .manual_h import ManualH, compute_manual_H, load_annotation, parse_points
from .model_fit import FitResult, draw_model_overlay, fit_model
from .rectify import rectify
from .uncertainty import UncertaintyMap, compute_uncertainty, save_heatmap, sigma_px_auto
from .validate import aspect_error_pct, parallelism_deg, vs_manual_cm

log = logging.getLogger(__name__)


# Outputs of the front end stages for one image with timings in seconds
@dataclass
class FrontEnd:
    image: np.ndarray
    mask: LineMask
    lines: list[Line]
    segments: np.ndarray
    keypoints: list[Keypoint]
    harris: np.ndarray
    timings: dict[str, float] = field(default_factory=dict)


# Runs the line mask and line detection and candidate keypoint stages on one image
def run_front_end(img: np.ndarray, cfg: dict[str, Any]) -> FrontEnd:
    t = {}
    t0 = time.perf_counter()
    lm = compute_line_mask(img, cfg)
    t["mask"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lines, segs = detect_lines(lm.mask, cfg)
    t["lines"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    kps, corners = candidate_keypoints(lines, lm.mask, cfg)
    t["keypoints"] = time.perf_counter() - t0
    return FrontEnd(img, lm, lines, segs, kps, corners, t)


# Writes the mask and lines and keypoints debug images for one image into a folder
def write_debug(fe: FrontEnd, debug_dir: Path) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / "02_mask.png"), fe.mask.mask)
    cv2.imwrite(str(debug_dir / "02_submasks.png"), mask_debug_image(fe.mask))
    cv2.imwrite(str(debug_dir / "03_lines.png"), draw_lines(fe.image, fe.lines, fe.segments))
    lines_img = draw_lines(fe.image, fe.lines)
    cv2.imwrite(str(debug_dir / "04_keypoints.png"), draw_keypoints(lines_img, fe.keypoints, fe.harris))


# Loads the image to process which is the median background for a clip folder or the file itself
def load_input(source: Path, cfg: dict[str, Any], debug_dir: Path | None) -> tuple[np.ndarray, bool | None]:
    if source.is_dir():
        bg = compute_background(source, cfg)
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / "01_background.png"), bg.image)
        return bg.image, bg.static_check
    img = cv2.imread(str(source))
    if img is None:
        raise IOError(f"cannot read {source}")
    return img, None


# Returns the ID used for output names which is game_clip for a clip folder or the file stem
def source_id(source: Path) -> str:
    return f"{source.parent.name}_{source.name}" if source.is_dir() else source.stem


# Everything produced for one source by the full pipeline
@dataclass
class Level1Run:
    result: Level1Result
    front: FrontEnd
    fit: FitResult
    rectified: np.ndarray | None
    unc_map: UncertaintyMap | None = None


# Loads the manual homography from an annotation file given directly or found in the annotations folder
def load_manual(sid: str, manual_path: Path | None, cfg: dict[str, Any]) -> ManualH | None:
    path = manual_path or resolve_path(cfg, "annotations_dir") / f"{sid}.json"
    if not Path(path).exists():
        return None
    return compute_manual_H(parse_points(load_annotation(path)["points"]))


# Builds the validation block with reprojection RMS and parallelism and aspect and agreement with the manual homography
def build_validation(fe: FrontEnd, H_i2c: np.ndarray | None, source: str, kps: dict[int, tuple[float, float]],
                     rms: float | None, manual: ManualH | None, cfg: dict[str, Any]) -> dict[str, Any]:
    val: dict[str, Any] = {"reproj_rms_px": rms, "parallelism_deg": None, "aspect_error_pct": None, "vs_manual_cm": None}
    if H_i2c is None or not np.all(np.isfinite(H_i2c)):
        return val
    model = CourtModel.from_config(cfg)
    val["parallelism_deg"] = parallelism_deg(fe.lines, H_i2c, model, cfg)
    if source == "auto":
        val["aspect_error_pct"] = aspect_error_pct(kps, H_i2c, model.centerline_keypoints())
        if manual is not None:
            val["vs_manual_cm"] = vs_manual_cm(H_i2c, manual.H_court2img, cfg)
    else:
        val["aspect_error_pct"] = aspect_error_pct(manual.points, H_i2c, KEYPOINTS)
    return val


# Monte Carlo uncertainty of the homography in use from the keypoints it was fitted to
def uncertainty_for(H_c2i: np.ndarray, source: str, ids: list[int], rms: float | None, manual: ManualH | None,
                    cfg: dict[str, Any]) -> UncertaintyMap:
    if source == "manual":
        return manual_uncertainty(manual, cfg)
    xy = CourtModel.from_config(cfg).centerline_keypoints()[np.array(ids) - 1]
    return compute_uncertainty(H_c2i, xy, sigma_px_auto(rms, len(ids), cfg), cfg)


# Monte Carlo uncertainty of a manual homography with the measured click noise
def manual_uncertainty(manual: ManualH, cfg: dict[str, Any]) -> UncertaintyMap:
    return compute_uncertainty(manual.H_court2img, KEYPOINTS[np.array(manual.ids) - 1], float(get(cfg, "unc.sigma_px_manual")), cfg)


# Runs the full pipeline on one image and falls back to the manual homography when the automatic fit fails
def process_image(img: np.ndarray, sid: str, cfg: dict[str, Any], static: bool | None = None,
                  manual: ManualH | None = None, debug_dir: Path | None = None) -> Level1Run:
    fe = run_front_end(img, cfg)
    t0 = time.perf_counter()
    fit = fit_model(fe.lines, fe.keypoints, fe.mask.mask, cfg)
    fe.timings["fit"] = time.perf_counter() - t0
    auto_ok = fit.status != "auto_failed" and fit.H_img2court is not None
    if auto_ok:
        source, status, H_i2c, H_c2i = "auto", fit.status, fit.H_img2court, fit.H_court2img
        kps, ids, rms = fit.keypoints_px, fit.inlier_ids, fit.reproj_rms_px
    elif manual is not None:
        source, status, H_i2c, H_c2i = "manual", "auto_failed", manual.H_img2court, manual.H_court2img
        kps, ids, rms = {}, manual.ids, (manual.rms_px if len(manual.ids) > 4 else None)
    else:
        source, status, H_i2c, H_c2i = "auto", "auto_failed", fit.H_img2court, fit.H_court2img
        kps, ids, rms = fit.keypoints_px, fit.inlier_ids, fit.reproj_rms_px
    rect = rectify(img, H_i2c, cfg) if H_i2c is not None else None
    result = Level1Result(
        clip_id=sid,
        source=source,
        status=status,
        static_check=static,
        image_size=(img.shape[1], img.shape[0]),
        H_img2court=H_i2c,
        H_court2img=H_c2i,
        H_img2court_manual=None if manual is None else manual.H_img2court,
        keypoints_px=kps,
        inlier_ids=ids,
        validation=build_validation(fe, H_i2c, source, kps, rms, manual, cfg),
        config_hash=config_hash(cfg),
        git_commit=git_commit(),
    )
    umap = None
    if get(cfg, "unc.enabled") and H_c2i is not None and (source == "manual" or status != "auto_failed"):
        umap = uncertainty_for(H_c2i, source, ids, rms, manual, cfg)
        result.uncertainty = {"sigma_px_used": umap.sigma_px, "boundary_sigma_cm": umap.summary(),
                              "map_file": f"{sid}_uncertainty.npz"}
        result.unc_map = umap
    if debug_dir is not None:
        write_debug(fe, debug_dir)
        model = CourtModel.from_config(cfg)
        cv2.imwrite(str(debug_dir / "06_model_overlay.png"), draw_model_overlay(img, H_c2i, model, kps))
        if rect is not None:
            cv2.imwrite(str(debug_dir / "07_rectified.png"), rect)
    return Level1Run(result, fe, fit, rect, umap)


# Writes the result file and the rectified image and the uncertainty map with its heat map
def save_outputs(run: Level1Run, out_dir: Path) -> Path:
    sid = run.result.clip_id
    out = run.result.save(out_dir / f"{sid}.json")
    if run.rectified is not None:
        cv2.imwrite(str(out_dir / f"{sid}_rectified.png"), run.rectified)
    if run.unc_map is not None:
        run.unc_map.save(out_dir / f"{sid}_uncertainty.npz")
        save_heatmap(run.unc_map, out_dir / f"{sid}_uncertainty.png", f"{sid} perpendicular 1 sigma cm")
    return out


# Command line that runs the full pipeline on one clip or image and writes the result and rectified and debug images
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run court detection and homography estimation on one clip folder or one image")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", type=Path, help="clip folder of frames")
    src.add_argument("--image", type=Path, help="single image")
    ap.add_argument("--manual", type=Path, default=None, help="manual annotation file used as the fallback")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    source = args.clip or args.image
    sid = source_id(source)
    out_dir = resolve_path(cfg, "outputs_dir")
    debug_dir = out_dir / "debug" / sid if get(cfg, "debug") else None
    img, static = load_input(source, cfg, debug_dir)
    run = process_image(img, sid, cfg, static, load_manual(sid, args.manual, cfg), debug_dir)
    out = save_outputs(run, out_dir)
    ms = "  ".join(f"{k} {v * 1000:.0f} ms" for k, v in run.front.timings.items())
    rms = run.result.validation["reproj_rms_px"]
    rms_txt = "none" if rms is None else f"{rms:.2f} px"
    print(f"{sid}  source {run.result.source}  status {run.result.status}  inliers {len(run.result.inlier_ids)}  "
          f"rms {rms_txt}  hypotheses {run.fit.n_hypotheses}  {ms}")
    print(f"result written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
