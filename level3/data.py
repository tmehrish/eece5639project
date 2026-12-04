from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from level2.dataset import STATUS_BOUNCE, clip_id_for, clips_for_game_names, list_frames, load_labels
from level2.io_schema import BallTrack, track_from_labels

from .io_schema import BounceReference, ReferenceEvent, SCHEMA_VERSION


@dataclass(frozen=True)
class Case:
    clip_id: str
    track: Path
    reference: Path | None
    group_id: str
    split: str


def _case_identity(clip_id: str, group_id: str, split: str) -> None:
    if not isinstance(clip_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", clip_id) is None:
        raise ValueError(f"unsafe clip_id {clip_id!r}; use letters, digits, dots, underscores or hyphens")
    if not isinstance(group_id, str) or not group_id.strip():
        raise ValueError("group_id must be a nonempty string")
    if split not in ("dev", "eval"):
        raise ValueError("split must be dev or eval")


def load_manifest(path: str | Path) -> list[Case]:
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported manifest schema version")
    if not isinstance(payload.get("cases"), list):
        raise ValueError("manifest cases must be a list")
    cases = []
    seen: set[str] = set()
    groups: dict[str, str] = {}
    for row in payload["cases"]:
        if not isinstance(row, dict) or not {"clip_id", "track", "reference", "group_id", "split"} <= row.keys():
            raise ValueError("each manifest case needs clip_id, track, reference, group_id and split")
        clip_id, group_id, split = row["clip_id"], row["group_id"], row["split"]
        _case_identity(clip_id, group_id, split)
        if clip_id in seen:
            raise ValueError(f"duplicate clip_id {clip_id}")
        if group_id in groups and groups[group_id] != split:
            raise ValueError(f"group {group_id} occurs in both dev and eval splits")
        seen.add(clip_id)
        groups[group_id] = split
        if not isinstance(row["track"], str) or not row["track"].strip():
            raise ValueError(f"case {clip_id} needs a track path")
        reference = row["reference"]
        if reference is not None and (not isinstance(reference, str) or not reference.strip()):
            raise ValueError(f"case {clip_id} reference must be a path or null")
        cases.append(Case(clip_id, (path.parent / row["track"]).resolve(),
                          (path.parent / reference).resolve() if reference is not None else None,
                          group_id, split))
    return cases


def reference_from_labels(clip_id: str, labels: pd.DataFrame, fps: float, n_frames: int,
                          group_id: str, split: str) -> BounceReference:
    _case_identity(clip_id, group_id, split)
    # Validate header fields before dividing by fps or considering a negative clip.
    reference = BounceReference(clip_id, fps, n_frames, [], group_id, split, "ground_truth")
    if not {"frame", "status"} <= set(labels.columns):
        raise ValueError(f"{clip_id}: complete frame and event status annotations are required")
    if n_frames == 0:
        raise ValueError(f"{clip_id}: no annotated frames")
    frames = pd.to_numeric(labels["frame"], errors="coerce").to_numpy(dtype=float)
    if len(frames) != n_frames or not np.array_equal(np.sort(frames), np.arange(n_frames)):
        raise ValueError(f"{clip_id}: annotations must cover every frame exactly once")
    statuses = pd.to_numeric(labels["status"], errors="coerce").to_numpy(dtype=float)
    if not np.isin(statuses, [0, 1, 2]).all():
        raise ValueError(f"{clip_id}: missing or unknown event status annotations (expected 0, 1 or 2)")
    bounce_frames = np.sort(frames[statuses == STATUS_BOUNCE])
    if len(bounce_frames):
        runs = np.split(bounce_frames, np.flatnonzero(np.diff(bounce_frames) != 1) + 1)
        reference.events = [ReferenceEvent(float((run[0] + run[-1]) / 2),
                                            float((run[0] + run[-1]) / (2 * fps))) for run in runs]
    reference.validate()
    return reference


def _fresh_output(output: Path) -> Path:
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"refusing to overwrite prepared or nonempty output {output}; choose a fresh directory")
    return output


def _write_prepared(output: Path, prepared: list[tuple[BallTrack, BounceReference]],
                    metadata: dict | None = None) -> Path:
    output = _fresh_output(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    # Exclusive creation also protects against another preparation claiming the directory.
    manifest = output / "manifest.json"
    with manifest.open("x", encoding="utf-8") as handle:
        for track, reference in prepared:
            track_path = Path("tracks") / f"{track.clip_id}.csv"
            reference_path = Path("references") / f"{track.clip_id}.json"
            track.save(output / track_path)
            reference.save(output / reference_path)
            rows.append({"clip_id": track.clip_id, "track": track_path.as_posix(),
                         "reference": reference_path.as_posix(), "group_id": reference.group_id,
                         "split": reference.split})
        json.dump({"schema_version": SCHEMA_VERSION, "cases": rows}, handle, indent=2, allow_nan=False)
        handle.write("\n")
    if metadata is not None:
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def prepare_demo(output: Path) -> Path:
    # Import the existing physics and camera, not the rendering pipeline's generation entry point.
    from level1.config import load_config
    from level1.synth import sample_camera
    from level2.synth import ball_positions

    _fresh_output(Path(output))
    cfg = load_config()
    fps, tb, restitution, friction = 30.0, 1.0, 0.75, 0.8
    prepared = []
    scenes = []
    for split, seeds in (("dev", (1301, 1302)), ("eval", (2701, 2702))):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            camera = sample_camera(rng, cfg)
            start = np.array([5.485 + rng.uniform(-1, 1), 2.0, -1.2])
            bounce_xy = np.array([5.485 + rng.uniform(-1.5, 1.5), 17.0 + rng.uniform(-1, 1)])
            group_id = f"scene_{seed}"
            crops = []
            # The positive crop ends before the model's next ground clamp. The negative
            # crop lies wholly before this same scene's first bounce, never in another split.
            for kind, start_sec, n_frames in (("bounce", tb - 14.35 / fps, 36), ("prebounce", 0.05, 20)):
                clip_id = f"{group_id}_{kind}"
                times = start_sec + np.arange(n_frames) / fps
                positions = ball_positions(times, start, bounce_xy, tb, restitution, friction)
                xy, depth = camera.project(positions)
                if not np.isfinite(xy).all() or not (depth > 0).all():
                    raise ValueError(f"synthetic trajectory {clip_id} has invalid projection")
                labels = pd.DataFrame({"frame": np.arange(n_frames), "x": xy[:, 0], "y": xy[:, 1]})
                track = track_from_labels(clip_id, labels, fps, n_frames, source="synthetic")
                events = [ReferenceEvent((tb - start_sec) * fps, tb - start_sec)] if kind == "bounce" else []
                reference = BounceReference(clip_id, fps, n_frames, events, group_id, split, "synthetic")
                prepared.append((track, reference))
                crops.append({"clip_id": clip_id, "start_sec": start_sec, "n_frames": n_frames})
            scenes.append({"group_id": group_id, "split": split, "seed": seed,
                           "start": start.tolist(), "bounce_xy": bounce_xy.tolist(), "tb": tb,
                           "e": restitution, "mu": friction,
                           "camera": {"K": camera.K.tolist(), "R": camera.R.tolist(), "t": camera.t.tolist()},
                           "crops": crops})
    metadata = {"schema_version": SCHEMA_VERSION, "fps": fps,
                "description": "Trajectory-only known projected 3D positions, not rendered video. "
                               "No occlusion, ball-detection or camera-estimation validation. "
                               "Fractional model bounce truth is stored separately in references.",
                "scenes": scenes}
    return _write_prepared(Path(output), prepared, metadata)


def prepare_tracknet(root: Path, output: Path, split: str, fps: float = 30.0,
                     splits_path: Path | None = None, limit: int | None = None) -> Path:
    root, output = Path(root), Path(output)
    _fresh_output(output)
    if split not in ("dev", "eval"):
        raise ValueError("split must be dev or eval")
    if isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Integral) or limit <= 0):
        raise ValueError("limit must be a positive integer")
    if not root.is_dir():
        raise FileNotFoundError(f"TrackNet root does not exist: {root}")
    splits_path = Path(splits_path) if splits_path is not None else Path(__file__).resolve().parents[1] / "configs" / "splits.yaml"
    with splits_path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    section = payload.get("tracknet") if isinstance(payload, dict) else None
    if not isinstance(section, dict):
        raise ValueError(f"{splits_path}: missing nested tracknet split section")
    for key in ("dev", "eval"):
        games = section.get(key)
        if not isinstance(games, list) or not games or any(
                not isinstance(game, str) or re.fullmatch(r"game[1-9][0-9]*", game) is None for game in games):
            raise ValueError(f"{splits_path}: tracknet.{key} must list gameN folder names")
        if len(games) != len(set(games)):
            raise ValueError(f"{splits_path}: duplicate game in tracknet.{key}")
    overlap = set(section["dev"]) & set(section["eval"])
    if overlap:
        raise ValueError(f"TrackNet split leakage: games in both dev and eval: {sorted(overlap)}")
    games = section[split]
    missing = [game for game in games if not (root / game).is_dir()]
    if missing:
        raise FileNotFoundError(f"missing requested TrackNet games under {root}: {', '.join(missing)}")
    clips = sorted(clips_for_game_names(root, games), key=lambda path: path.as_posix())
    empty_games = sorted(set(games) - {clip.parent.name for clip in clips})
    if empty_games:
        raise FileNotFoundError(f"no TrackNet clip folders for requested games: {', '.join(empty_games)}")
    if limit is not None:
        clips = clips[:limit]
    prepared = []
    for clip in clips:
        frames = list_frames(clip)
        labels = load_labels(clip)
        clip_id = clip_id_for(clip)
        reference = reference_from_labels(clip_id, labels, fps, len(frames), clip.parent.name, split)
        track = track_from_labels(clip_id, labels, fps, len(frames), source="ground_truth")
        prepared.append((track, reference))
    return _write_prepared(output, prepared, {
        "schema_version": SCHEMA_VERSION, "source": "ground_truth", "split": split, "fps": fps,
        "description": "Known TrackNet label positions, not tracker predictions. Event annotations "
                       "are frame-quantized; consecutive bounce labels are represented by their midpoint.",
    })
