from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import level2.detect as detector_module
import level2.tracker as tracker_module
from level1.api import load_level1
from level1.background import list_frames, median_background, sample_evenly
from level1.config import config_hash, git_commit
from level2.config import load_config
from level2.court_prior import prior_from_result
from level2.detect import BallDetector
from level2.tracker import track_candidates

from .output import output_directory


@dataclass(frozen=True)
class TrackerArtifact:
    track_path: Path
    provenance_path: Path
    frames_dir: Path
    media_start_frame: int
    image_size: tuple[int, int]
    fps: float
    n_frames: int


def track_frame_directory(frames_dir: str | Path, output: str | Path, *, clip_id: str,
                          fps: float, domain: str, expected_image_size: tuple[int, int] | None = None,
                          config_path: str | Path | None = None, court_path: str | Path | None = None,
                          media_start_frame: int | None = None) -> TrackerArtifact:
    """Run the existing Level 2 detector/tracker on decoded pixels, without labels.

    Domain is an explicit provenance claim by the input provider, not inferred from
    the CSV source tag. Numeric filenames provide an original-frame anchor unless
    the caller supplies an explicit anchor for a renamed/cropped sequence.
    """
    import json

    frames_dir, output = Path(frames_dir).resolve(), Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"refusing to overwrite tracker output {output}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", clip_id):
        raise ValueError("clip_id must be a safe simple filename")
    if domain not in ("real_video", "synthetic_render"):
        raise ValueError("domain must distinguish real_video from synthetic_render")
    if isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    paths = list_frames(frames_dir)
    numeric = all(path.stem.isdecimal() for path in paths)
    if numeric:
        indices = np.asarray([int(path.stem) for path in paths])
        if not np.array_equal(indices, np.arange(indices[0], indices[0] + len(indices))):
            raise ValueError("numeric source frames must be contiguous and correctly ordered")
    if media_start_frame is None:
        if not numeric:
            raise ValueError("nonnumeric filenames require an explicit media_start_frame")
        media_start_frame = int(indices[0])
        anchor_source = "numeric_filenames"
    else:
        if type(media_start_frame) is not int or media_start_frame < 0:
            raise ValueError("media_start_frame must be a nonnegative integer")
        anchor_source = "declared"

    first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise OSError(f"could not decode source frame {paths[0]}")
    image_size = (first.shape[1], first.shape[0])
    if expected_image_size is not None and tuple(expected_image_size) != image_size:
        raise ValueError(f"source image size {image_size} differs from declared annotation size {expected_image_size}")

    def read_frame(path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"could not decode source frame {path}")
        if (image.shape[1], image.shape[0]) != image_size:
            raise ValueError(f"source frame dimensions changed at {path}")
        return image

    def frames():
        for path in paths:
            yield read_frame(path)

    cfg = load_config(config_path)
    cfg["fps"] = float(fps)
    if cfg.get("court_prior") is None:
        cfg["court_prior"] = {}
    cfg["court_prior"]["use"] = court_path is not None
    prior = None
    if court_path is not None:
        court = load_level1(court_path)
        if court.clip_id != clip_id or tuple(court.image_size) != image_size:
            raise ValueError("court prior clip or image size does not match source media")
        try:
            prior = prior_from_result(court, cfg)
        except KeyError as exc:
            raise ValueError(f"explicitly requested court prior configuration is missing {exc.args[0]!r}") from exc
        if prior is None:
            raise ValueError("explicitly requested court prior is unusable")
    with output_directory(output) as staging:
        background = None
        selected_background = []
        if cfg["detector"]["method"] == "median":
            # Identical evenly sampled median as Level2, without buffering every frame.
            selected_background = sample_evenly(paths, int(cfg["detector"]["bg_num_frames"]))
            background, _, _ = median_background([read_frame(path) for path in selected_background], float("inf"))
        candidates = BallDetector(cfg, prior).detect_clip(frames, background)
        if len(candidates) != len(paths):
            raise RuntimeError("detector output does not cover every source frame")
        revision, digest = git_commit(), config_hash(cfg)
        track = track_candidates(candidates, clip_id, cfg, court_prior=prior is not None,
                                 config_hash=digest, git_commit=revision)
        if track.source != "tracker":
            raise RuntimeError("Level 2 did not produce a tracker-source trajectory")
        files = [{"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path in paths]
        provenance = {
            "schema_version": "1.0", "clip_id": clip_id, "domain": domain,
            "source": "tracker", "frames_dir": str(frames_dir),
            "media_start_frame": media_start_frame, "frame_anchor_source": anchor_source,
            "n_frames": len(paths), "fps": float(fps), "image_size": image_size,
            "config_hash": digest, "git_commit": revision, "effective_level2_config": cfg,
            "court_prior": prior is not None,
            "court_result": str(Path(court_path).resolve()) if court_path is not None else None,
            "background_samples": [path.name for path in selected_background],
            "level2_sources": {
                "detect.py": hashlib.sha256(Path(detector_module.__file__).read_bytes()).hexdigest(),
                "tracker.py": hashlib.sha256(Path(tracker_module.__file__).read_bytes()).hexdigest(),
            },
            "input_files": files,
            "inference_inputs": "decoded BGR images, FPS, frozen tracker configuration and optional court prior; no ball/event labels",
            "domain_note": "Input domain is declared by the media provider; source=tracker alone does not prove real-video origin.",
        }
        track.save(staging / f"{clip_id}.csv")
        (staging / "provenance.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    track_path = output / f"{clip_id}.csv"
    provenance_path = output / "provenance.json"
    return TrackerArtifact(track_path, provenance_path, frames_dir, media_start_frame,
                           image_size, float(fps), len(paths))
