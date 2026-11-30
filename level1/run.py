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
from .config import get, load_config, resolve_path
from .keypoints import Keypoint, candidate_keypoints, draw_keypoints
from .line_detect import Line, detect_lines, draw_lines
from .line_mask import LineMask, compute_line_mask, mask_debug_image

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


# Command line that runs the implemented stages on one clip or image and writes debug images
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run court detection on one clip folder or one image")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", type=Path, help="clip folder of frames")
    src.add_argument("--image", type=Path, help="single image")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    source = args.clip or args.image
    sid = source_id(source)
    debug_dir = resolve_path(cfg, "outputs_dir") / "debug" / sid if get(cfg, "debug") else None
    img, static = load_input(source, cfg, debug_dir)
    fe = run_front_end(img, cfg)
    if debug_dir is not None:
        write_debug(fe, debug_dir)
    n_base = sum(l.family == "baseline" for l in fe.lines)
    n_side = len(fe.lines) - n_base
    ms = "  ".join(f"{k} {v * 1000:.0f} ms" for k, v in fe.timings.items())
    print(f"{sid}  static {static}  lines {n_base} baseline and {n_side} sideline  candidates {len(fe.keypoints)}  {ms}")
    if debug_dir is not None:
        print(f"debug images in {debug_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
