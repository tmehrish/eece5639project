from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .background import compute_background, list_frames
from .config import get, load_config, resolve_path
from .court_model import CORNER_KEYPOINTS, KEYPOINT_NAMES, default_model
from .homography import DegenerateConfigurationError, apply_homography
from .manual_h import ANNOTATION_SCHEMA, check_corner_layout, compute_manual_H

log = logging.getLogger(__name__)

MAIN_WIN, ZOOM_WIN = "annotate", "zoom"
FULL_ORDER = tuple(range(1, 15))



# Records clicks in a fixed keypoint order with skip and undo
class ClickSession:
    # Starts an empty session for the given keypoint order
    def __init__(self, order: tuple[int, ...], allow_skip: bool):
        self.order = tuple(order)
        self.allow_skip = allow_skip
        self.points: dict[int, tuple[float, float] | None] = {}
        self._history: list[int] = []

    # Returns the next keypoint ID to click or None when all are done
    @property
    def current(self) -> int | None:
        for k in self.order:
            if k not in self.points:
                return k
        return None

    # True once every keypoint in the order is clicked or skipped
    @property
    def done(self) -> bool:
        return self.current is None

    # Places the current keypoint at u v and does nothing once done
    def click(self, u: float, v: float) -> None:
        k = self.current
        if k is None:
            return
        self.points[k] = (float(u), float(v))
        self._history.append(k)

    # Marks the current keypoint as skipped and returns False if skipping is not allowed
    def skip(self) -> bool:
        k = self.current
        if k is None or not self.allow_skip:
            return False
        self.points[k] = None
        self._history.append(k)
        return True

    # Removes the most recent click or skip
    def undo(self) -> None:
        if self._history:
            del self.points[self._history.pop()]

    # Returns only the clicked points without the skipped ones
    def clicked(self) -> dict[int, tuple[float, float]]:
        return {k: v for k, v in self.points.items() if v is not None}

    # Returns all points in JSON form with skipped points as None
    def json_points(self) -> dict[str, list[float] | None]:
        return {str(k): (None if self.points.get(k) is None else list(self.points[k])) for k in self.order}

    # Returns the reasons the session cannot be saved yet or an empty list if it can
    def save_problems(self) -> list[str]:
        if not self.done:
            return [f"not finished and next is keypoint {self.current}"]
        pts = self.clicked()
        if len(pts) < 4:
            return [f"need at least 4 clicked points but have {len(pts)}"]
        problems = check_corner_layout(pts)
        if not problems:
            try:
                compute_manual_H(pts)
            except (ValueError, DegenerateConfigurationError) as e:
                problems.append(str(e))
        return problems


# Draws text on a black box so it stays readable on any background
def _text(img: np.ndarray, s: str, org: tuple[int, int], color=(255, 255, 255), scale=0.55) -> None:
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# Projects every on plane model line into the image through H_court2img
def _model_segments_px(H_court2img: np.ndarray) -> list[np.ndarray]:
    model = default_model()
    return [apply_homography(H_court2img, model.outer_edge(l.name)) for l in model.lines(on_plane_only=True)]


# Runs the click loop with main and zoom windows on one image and returns save next or quit
def annotate_image(image: np.ndarray, title: str, session: ClickSession, cfg: dict[str, Any]) -> str:
    zoom = int(get(cfg, "annotate.zoom"))
    hs = int(get(cfg, "annotate.zoom_half_size"))
    ds = float(get(cfg, "annotate.display_scale"))
    h, w = image.shape[:2]
    pad = hs + 1
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    st: dict[str, Any] = {"center": (w // 2, h // 2), "overlay": True, "msg": ""}

    # Mouse handler for the main window that moves the zoom center and places points
    def on_main(event, x, y, flags, _):
        u, v = (x + 0.5) / ds - 0.5, (y + 0.5) / ds - 0.5
        if event == cv2.EVENT_MOUSEMOVE:
            st["center"] = (int(round(u)), int(round(v)))
        elif event == cv2.EVENT_LBUTTONDOWN:
            session.click(u, v)
            st["msg"] = ""

    # Mouse handler for the zoom window that places points at sub pixel positions
    def on_zoom(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            cx, cy = st["center"]
            session.click(cx - hs + (x + 0.5) / zoom - 0.5, cy - hs + (y + 0.5) / zoom - 0.5)
            st["msg"] = ""

    cv2.namedWindow(MAIN_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(ZOOM_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(MAIN_WIN, on_main)
    cv2.setMouseCallback(ZOOM_WIN, on_zoom)

    while True:
        disp = image.copy()
        pts = session.clicked()
        if st["overlay"] and len(pts) >= 4:
            try:
                H_c2i = compute_manual_H(pts).H_court2img
                for seg in _model_segments_px(H_c2i):
                    p0, p1 = np.round(seg * 16).astype(np.int32)
                    cv2.line(disp, tuple(p0), tuple(p1), (255, 255, 0), 1, cv2.LINE_AA, 4)
            except (ValueError, DegenerateConfigurationError):
                pass
        for k, (u, v) in pts.items():
            c = (int(round(u * 16)), int(round(v * 16)))
            cv2.circle(disp, c, 5 * 16, (0, 0, 255), 1, cv2.LINE_AA, 4)
            _text(disp, str(k), (int(u) + 7, int(v) - 7), (0, 255, 255), 0.5)
        if ds != 1.0:
            disp = cv2.resize(disp, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
        cur = session.current
        head = (f"{title}   click {cur} {KEYPOINT_NAMES[cur]}" if cur is not None
                else f"{title}   done   w to save   u to undo   n for next clip")
        _text(disp, head, (10, 24), (0, 255, 0))
        keys = "u undo  m overlay  w save  n next  q quit" + ("  s skip" if session.allow_skip else "")
        _text(disp, keys, (10, disp.shape[0] - 10), (200, 200, 200), 0.45)
        if st["msg"]:
            _text(disp, st["msg"], (10, 52), (0, 0, 255))
        cv2.imshow(MAIN_WIN, disp)

        cx, cy = st["center"]
        cx, cy = min(max(cx, 0), w - 1), min(max(cy, 0), h - 1)
        st["center"] = (cx, cy)
        crop = padded[cy - hs + pad: cy + hs + 1 + pad, cx - hs + pad: cx + hs + 1 + pad]
        zimg = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        mid = int((hs + 0.5) * zoom)
        cv2.line(zimg, (mid, 0), (mid, zimg.shape[0]), (0, 255, 0), 1)
        cv2.line(zimg, (0, mid), (zimg.shape[1], mid), (0, 255, 0), 1)
        for k, (u, v) in pts.items():
            zx, zy = (u - (cx - hs) + 0.5) * zoom, (v - (cy - hs) + 0.5) * zoom
            if 0 <= zx < zimg.shape[1] and 0 <= zy < zimg.shape[0]:
                cv2.circle(zimg, (int(zx), int(zy)), 4, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imshow(ZOOM_WIN, zimg)

        key = cv2.waitKeyEx(15)
        if cv2.getWindowProperty(MAIN_WIN, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"
        if key == -1:
            continue
        k = key & 0xFF
        if k in (ord("u"), 8, 127):
            session.undo()
            st["msg"] = ""
        elif k == ord("s"):
            if not session.skip():
                st["msg"] = "skipping is only allowed in full mode"
        elif k == ord("m"):
            st["overlay"] = not st["overlay"]
        elif k in (ord("w"), 13, 10):
            problems = session.save_problems()
            if not problems:
                return "save"
            st["msg"] = "cannot save since " + " and ".join(problems)
        elif k == ord("n"):
            return "next"
        elif k in (ord("q"), 27):
            return "quit"


# Sort key that orders Clip2 before Clip10
def _natural_key(p: Path) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


# Parses a game list such as 7-10 or 1 3 5-6 into sorted game numbers
def parse_games(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


# Lists the clip folders of the given TrackNet games in natural order
def clips_for_games(root: Path, games: list[int]) -> list[Path]:
    clips = []
    for g in games:
        gdir = root / f"game{g}"
        if not gdir.is_dir():
            raise FileNotFoundError(f"missing game folder {gdir}")
        clips += sorted((p for p in gdir.iterdir() if p.is_dir() and p.name.lower().startswith("clip")),
                        key=_natural_key)
    return clips


# Returns the clip ID made of the game and clip folder names
def clip_id_for(clip_dir: Path) -> str:
    return f"{clip_dir.parent.name}_{clip_dir.name}"


# Returns where to save an annotation with repeat sessions getting the next free numbered file
def output_path(ann_dir: Path, clip_id: str, annotator: str, repeat: bool) -> Path:
    if not repeat:
        return ann_dir / f"{clip_id}.json"
    rdir = ann_dir / "repeat"
    n = 1
    while (rdir / f"{clip_id}__{annotator}__{n}.json").exists():
        n += 1
    return rdir / f"{clip_id}__{annotator}__{n}.json"


# Loads the image to annotate which is the median background by default with its description and static flag
def load_frame(source: Path, frame_index: int | None, cfg: dict[str, Any]) -> tuple[np.ndarray, dict, bool | None]:
    if source.is_file():
        img = cv2.imread(str(source))
        if img is None:
            raise IOError(f"cannot read {source}")
        return img, {"type": "image", "path": str(source)}, None
    if frame_index is not None:
        p = list_frames(source)[frame_index]
        return cv2.imread(str(p)), {"type": "frame", "path": str(p)}, None
    bg = compute_background(source, cfg)
    desc = {"type": "median", "clip_dir": str(source), "n_frames": len(bg.frame_paths),
            "frames": [p.name for p in bg.frame_paths]}
    debug_dir = resolve_path(cfg, "outputs_dir") / "debug" / clip_id_for(source)
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / "01_background.png"), bg.image)
    return bg.image, desc, bg.static_check


# Command line that annotates one clip or one image or every unannotated clip of a set of games
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Click court keypoints to get a reference homography")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", type=Path, help="TrackNet clip folder")
    src.add_argument("--image", type=Path, help="single image such as a TCD frame")
    src.add_argument("--games", help="TrackNet game numbers such as 7-10")
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--mode", choices=("corners", "full"), default=None)
    ap.add_argument("--frame", type=int, default=None, help="annotate this raw frame instead of the median")
    ap.add_argument("--repeat", action="store_true", help="save a numbered copy for the repeatability study")
    ap.add_argument("--redo", action="store_true", help="re-annotate clips that already have a file")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    mode = args.mode or get(cfg, "annotate.default_mode")
    order = CORNER_KEYPOINTS if mode == "corners" else FULL_ORDER
    ann_dir = resolve_path(cfg, "annotations_dir")

    if args.games:
        sources = clips_for_games(resolve_path(cfg, "tracknet_root"), parse_games(args.games))
    else:
        sources = [args.clip or args.image]

    n_saved = 0
    for i, source in enumerate(sources):
        clip_id = source.stem if source.is_file() else clip_id_for(source)
        out = output_path(ann_dir, clip_id, args.annotator, args.repeat)
        if out.exists() and not args.redo:
            print(f"{i + 1} of {len(sources)}  {clip_id} is already annotated so skipping")
            continue
        print(f"{i + 1} of {len(sources)}  {clip_id} loading")
        img, frame_desc, static = load_frame(source, args.frame, cfg)
        if static is False:
            print(f"  warning {clip_id} may contain a camera cut so check the background")
        session = ClickSession(order, allow_skip=(mode == "full"))
        result = annotate_image(img, f"{i + 1} of {len(sources)}  {clip_id}", session, cfg)
        if result == "save":
            record = {
                "schema": ANNOTATION_SCHEMA,
                "clip_id": clip_id,
                "mode": mode,
                "annotator": args.annotator,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "frame_used": frame_desc,
                "static_check": static,
                "image_size": [int(img.shape[1]), int(img.shape[0])],
                "points": session.json_points(),
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump(record, f, indent=2)
            n_saved += 1
            print(f"  saved {out}")
        elif result == "quit":
            break
    cv2.destroyAllWindows()
    print(f"saved {n_saved} annotations and next run python -m level1.manual_h export")
    return 0


if __name__ == "__main__":
    sys.exit(main())
