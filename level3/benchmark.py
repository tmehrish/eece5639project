from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from level1.config import load_config
from level1.synth import sample_camera
from level2.io_schema import BallTrack, track_from_labels
from level2.synth import BALL_RADIUS_M, G

from .data import _fresh_output, _write_prepared, reference_from_labels
from .io_schema import BounceReference, ReferenceEvent, SCHEMA_VERSION


def _ballistic_positions(times: np.ndarray, event_sec: float, point: np.ndarray,
                         velocity_before: np.ndarray, velocity_after: np.ndarray) -> np.ndarray:
    """Continuous ball-center flight in the existing court frame (Z points down)."""
    dt = np.asarray(times, dtype=float) - event_sec
    velocities = np.where((dt <= 0)[:, None], velocity_before, velocity_after)
    positions = point + dt[:, None] * velocities
    positions[:, 2] += 0.5 * G * dt ** 2
    return positions


def _track(clip_id: str, xy: np.ndarray, fps: float) -> BallTrack:
    labels = pd.DataFrame({"frame": np.arange(len(xy)), "x": xy[:, 0], "y": xy[:, 1]})
    return track_from_labels(clip_id, labels, fps, len(xy), source="synthetic")


def prepare_benchmark(output: Path, scenes_per_split: int = 1) -> Path:
    """Prepare independent seeded scene families, never selecting by detector output.

    Each family contains four views of the same physical bounce and two distinct
    negative shots. References remain separate from the observation-only tracks.
    """
    if isinstance(scenes_per_split, bool) or not isinstance(scenes_per_split, Integral) or scenes_per_split < 1:
        raise ValueError("scenes_per_split must be a positive integer")
    output = _fresh_output(Path(output))
    cfg = load_config()
    fps, n_frames = 30.0, 37
    times = np.arange(n_frames) / fps
    prepared: list[tuple[BallTrack, BounceReference]] = []
    scenes = []
    for split, split_seed in (("dev", 441013), ("eval", 917123)):
        for scene_index in range(int(scenes_per_split)):
            seed = [split_seed, scene_index]
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            camera = sample_camera(rng, cfg)
            # Choose truth before projecting/corrupting; never round to sampled frames.
            contact_frame = float(rng.integers(16, 20) + rng.uniform(0.12, 0.88))
            contact_sec = contact_frame / fps
            point = np.array([rng.uniform(4.0, 7.0), rng.uniform(16.0, 18.0), -BALL_RADIUS_M])
            incoming = np.array([rng.uniform(-2.0, 2.0), rng.uniform(4.0, 7.0), rng.uniform(6.5, 8.0)])
            restitution, friction = float(rng.uniform(0.65, 0.85)), float(rng.uniform(0.72, 0.95))
            outgoing = incoming * np.array([friction, friction, -restitution])
            # Apex and racket impulse are intentionally negative even if an image-space
            # change-point detector mistakes the latter for a ground bounce.
            apex_point = point + np.array([rng.uniform(-0.5, 0.5), 0.0, -rng.uniform(3.0, 3.6)])
            apex_velocity = np.array([rng.uniform(-2.0, 2.0), rng.uniform(4.0, 7.0), 0.0])
            hit_point = point + np.array([rng.uniform(-0.5, 0.5), 0.0, -rng.uniform(2.8, 3.4)])
            hit_before = np.array([rng.uniform(-2.0, 2.0), rng.uniform(4.0, 7.0), rng.uniform(1.0, 2.0)])
            hit_after = np.array([rng.uniform(-3.0, 3.0), rng.uniform(-7.0, -4.0), -rng.uniform(2.5, 4.0)])
            trajectories = {
                "bounce": {"point": point.tolist(), "velocity_before": incoming.tolist(),
                           "velocity_after": outgoing.tolist(), "event_sec": contact_sec},
                "apex": {"point": apex_point.tolist(), "velocity_before": apex_velocity.tolist(),
                         "velocity_after": apex_velocity.tolist(), "event_sec": contact_sec},
                "hit": {"point": hit_point.tolist(), "velocity_before": hit_before.tolist(),
                        "velocity_after": hit_after.tolist(), "event_sec": contact_sec},
            }
            projected = {}
            for name, shot in trajectories.items():
                positions = _ballistic_positions(times, shot["event_sec"], np.asarray(shot["point"]),
                                                np.asarray(shot["velocity_before"]), np.asarray(shot["velocity_after"]))
                xy, depth = camera.project(positions)
                if not np.isfinite(xy).all() or not (depth > 0).all():
                    raise ValueError(f"invalid projection for {split} scene {scene_index} {name}")
                # This short flight ends before the next contact; no ground clamping.
                if np.any(positions[:, 2] >= -BALL_RADIUS_M):
                    raise ValueError(f"trajectory crosses the ground in {split} scene {scene_index} {name}")
                shot["start_position"] = positions[0].tolist()
                projected[name] = xy
            group_id = f"benchmark_{split}_{scene_index:04d}"
            cases = []
            center = int(np.floor(contact_frame))
            for kind, shot_name, noise, corruption_id in (
                ("clean_bounce", "bounce", 0.0, 0),
                ("noisy_bounce", "bounce", 0.65, 1),
                ("dropout_outlier_bounce", "bounce", 0.65, 2),
                ("long_occlusion_bounce", "bounce", 0.0, 3),
                ("flight_apex_negative", "apex", 0.0, 4),
                ("above_ground_hit_negative", "hit", 0.0, 5),
            ):
                clip_id = f"{group_id}_{kind}"
                corruption_seed = [split_seed, scene_index, 100 + corruption_id]
                corruption_rng = np.random.default_rng(np.random.SeedSequence(corruption_seed))
                xy = projected[shot_name].copy()
                if noise:
                    xy += corruption_rng.normal(0.0, noise, xy.shape)
                missing_frames: list[int] = []
                outliers = []
                if kind == "dropout_outlier_bounce":
                    missing_frames = [center - 4, center - 3]
                    offset = np.array([19.0, -24.0])
                    outlier_frame = center + 4
                    xy[outlier_frame] += offset
                    outliers = [{"frame": outlier_frame, "offset_px": offset.tolist()}]
                elif kind == "long_occlusion_bounce":
                    missing_frames = list(range(center - 6, center + 8))
                xy[missing_frames] = np.nan
                track = _track(clip_id, xy, fps)
                events = [ReferenceEvent(contact_frame, contact_sec)] if shot_name == "bounce" else []
                reference = BounceReference(clip_id, fps, n_frames, events, group_id, split, "synthetic")
                prepared.append((track, reference))
                cases.append({"clip_id": clip_id, "case_type": kind, "trajectory": shot_name,
                              "source": "synthetic", "noise_sigma_px": noise,
                              "corruption_seed": corruption_seed, "missing_frames": missing_frames,
                              "outliers": outliers})
            scenes.append({"group_id": group_id, "split": split, "seed": seed,
                           "contact_frame": contact_frame, "contact_sec": contact_sec,
                           "restitution": restitution, "horizontal_retention": friction,
                           "camera": {"K": camera.K.tolist(), "R": camera.R.tolist(), "t": camera.t.tolist()},
                           "trajectories": trajectories, "cases": cases})
    metadata = {
        "schema_version": SCHEMA_VERSION, "fps": fps, "n_frames": n_frames,
        "source": "synthetic", "benchmark": "trajectory_stress",
        "description": "Known projected 3D ball-center trajectories, not rendered or real video performance.",
        "assumptions": [
            "Court coordinates and sampled pinhole camera reuse Level1; gravity and ball radius reuse Level2.",
            "Short ballistic flights meet continuously at z=-ball_radius; restitution and horizontal damping act instantaneously.",
            "No aerodynamic drag, spin, rolling, motion blur, real detector, camera estimation or rendered visibility model.",
            "Missing detections and isolated outliers are imposed observation corruptions, not simulated visual occluders.",
            "Above-ground racket hits have no bounce reference, despite potentially indistinguishable image-space impulses.",
            "All six cases are retained regardless of detection success, including occluded positives and ambiguous negatives.",
            "Exact fractional truth is synthetic only; these cases cannot establish real-video subframe accuracy.",
        ],
        "scenes": scenes,
    }
    return _write_prepared(output, prepared, metadata)


_PUBLIC_REVISION = "829c69c22b1ae6163fd8f0463bbffaa6112284f5"
_PUBLIC_FRAME = re.compile(r"(?:^|/)(game[1-9][0-9]*)/([A-Za-z0-9][A-Za-z0-9_.-]*)/([0-9]+)\.(?:jpg|png)$")


def prepare_public_annotations(labels_dir: Path, output: Path, split: str,
                               limit: int | None = None) -> Path:
    """Prepare complete real annotation suffixes without images or inferred labels.

    The upstream generator shuffles frames across train/val and drops frames 0,1.
    Merge first, split by actual game, and retain only complete observed suffixes.
    """
    output = _fresh_output(Path(output))
    if split not in ("dev", "eval"):
        raise ValueError("split must be dev or eval")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1):
        raise ValueError("limit must be a positive integer")
    if limit is not None:
        limit = int(limit)
    splits_path = Path(__file__).resolve().parents[1] / "configs" / "splits.yaml"
    section = yaml.safe_load(splits_path.read_text(encoding="utf-8"))["tracknet"]
    for name in ("dev", "eval"):
        games = section[name]
        if not isinstance(games, list) or not games or any(
                not isinstance(game, str) or re.fullmatch(r"game[1-9][0-9]*", game) is None for game in games):
            raise ValueError(f"invalid tracknet.{name} game split")
        if len(games) != len(set(games)):
            raise ValueError(f"duplicate games in tracknet.{name}")
    if set(section["dev"]) & set(section["eval"]):
        raise ValueError("TrackNet split leakage: games occur in both splits")
    sources, tables = [], []
    required = {"path1", "path2", "path3", "gt_path", "x-coordinate", "y-coordinate", "status", "visibility"}
    for name in ("labels_train.csv", "labels_val.csv"):
        path = Path(labels_dir) / name
        raw = path.read_bytes()
        table = pd.read_csv(io.BytesIO(raw))
        if not required <= set(table.columns):
            raise ValueError(f"{path}: missing required columns {sorted(required - set(table.columns))}")
        tables.append(table[sorted(required)])
        sources.append({"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
                        "bytes": len(raw), "rows": len(table),
                        "expected_public_url": f"https://raw.githubusercontent.com/tan1199/TrackNet/{_PUBLIC_REVISION}/{name}"})
    rows = pd.concat(tables, ignore_index=True)
    identities = []
    for _, row in rows.iterrows():
        identities_row = []
        for column in ("path1", "gt_path", "path2", "path3"):
            match = _PUBLIC_FRAME.search(str(row[column]))
            if match is None:
                raise ValueError(f"unrecognized original frame path in {column}: {row[column]!r}")
            game, clip, frame = match.groups()
            identities_row.append((game, clip, int(frame)))
        game, clip, frame = identities_row[0]
        expected = [(game, clip, frame), (game, clip, frame - 1), (game, clip, frame - 2)]
        if identities_row[1:] != expected:
            raise ValueError(f"annotated path1/gt_path or preceding path2/path3 disagree at {row['path1']}")
        identities.append((game, clip, frame))
    rows[["game", "clip", "original_frame"]] = pd.DataFrame(identities, index=rows.index)
    selected = rows[rows["game"].isin(section[split])]
    if selected.empty:
        raise ValueError(f"no annotation clips for actual-match split {split}")
    eligible, excluded = [], []
    for (game, clip), original in selected.groupby(["game", "clip"], sort=True):
        unique = original.drop_duplicates()
        if unique["original_frame"].duplicated().any():
            raise ValueError(f"{game}/{clip}: conflicting duplicate frame annotations")
        ordered = unique.sort_values("original_frame").reset_index(drop=True)
        frames = ordered["original_frame"].to_numpy(dtype=int)
        if frames[0] != 2 or not np.array_equal(frames, np.arange(2, frames[-1] + 1)):
            raise ValueError(f"{game}/{clip}: expected contiguous observed suffix starting at original frame 2")
        statuses = pd.to_numeric(ordered["status"], errors="coerce").to_numpy(dtype=float)
        invalid = ~np.isin(statuses, [0, 1, 2])
        if invalid.any():
            excluded.append({"original_clip": f"{game}/{clip}", "reason": "missing_or_unknown_status",
                             "invalid_status_rows": int(invalid.sum()), "observed_rows": len(ordered)})
            continue
        eligible.append((f"{game}/{clip}", ordered, len(original) - len(unique)))
    # Eligibility tests annotation completeness, never event presence or fit quality.
    eligible.sort(key=lambda item: item[0])
    retained = eligible if limit is None else eligible[:limit]
    if not retained:
        raise ValueError(f"no complete annotated suffixes in {split}; excluded: {json.dumps(excluded)}")
    prepared, cases = [], []
    fps = 30.0
    for original_clip, ordered, duplicate_count in retained:
        game, clip = original_clip.split("/")
        clip_id = f"{game}_{clip}"
        visibility = pd.to_numeric(ordered["visibility"], errors="coerce").to_numpy(dtype=float)
        if not np.isin(visibility, [0, 1, 2, 3]).all():
            raise ValueError(f"{original_clip}: unknown or missing visibility")
        xy = ordered[["x-coordinate", "y-coordinate"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        visible = visibility != 0
        if not np.isfinite(xy[visible]).all():
            raise ValueError(f"{original_clip}: visible detections require finite coordinates")
        xy[~visible] = np.nan
        labels = pd.DataFrame({"frame": np.arange(len(ordered)), "status": ordered["status"].to_numpy(),
                               "x": xy[:, 0], "y": xy[:, 1]})
        track = track_from_labels(clip_id, labels, fps, len(labels), source="ground_truth")
        reference = reference_from_labels(clip_id, labels, fps, len(labels), game, split)
        prepared.append((track, reference))
        cases.append({"clip_id": clip_id, "original_clip": original_clip, "group_id": game,
                      "original_start_frame": 2, "original_end_frame": int(ordered["original_frame"].iloc[-1]),
                      "original_time_offset_sec": 2 / fps, "n_frames": len(ordered),
                      "first_annotated_path": str(ordered["path1"].iloc[0]),
                      "last_annotated_path": str(ordered["path1"].iloc[-1]),
                      "identical_duplicate_rows_removed": duplicate_count})
    metadata = {
        "schema_version": SCHEMA_VERSION, "source": "ground_truth", "split": split, "fps": fps,
        "benchmark": "public_annotation_complete_suffix_subset", "sources": sources,
        "actual_match_splits": section, "eligible_clips_before_limit": len(eligible),
        "limit": limit, "excluded_clips": excluded, "cases": cases,
        "description": "Real TrackNet-derived annotations only, not tracker predictions or full-match accuracy.",
        "coordinate_evidence": {
            "url": f"https://raw.githubusercontent.com/tan1199/TrackNet/{_PUBLIC_REVISION}/generate_groundtruth.py",
            "interpretation": "Generator preserves Label.csv x/y as original 1280x720 pixel coordinates; "
                              "create_gt_images indexes these directly. path1 and gt_path identify the annotated frame; "
                              "path2 and path3 are its two preceding frames.",
        },
        "status_semantics": "Repository convention: 0 flight / 1 hit / 2 bounce. Independent public "
                            "yastrebksv/TrackNet bounce training code also defines target=(status==2); "
                            "this is not physical contact verification.",
        "bounce_status_evidence_url": "https://raw.githubusercontent.com/yastrebksv/TrackNet/main/bounce_train.py",
        "limitations": [
            "Only complete observed annotation suffixes are included; every excluded clip and invalid-row count is reported.",
            "Original frames 0 and 1 are absent in the source generator and are trimmed, never fabricated.",
            "Last observed frame is not an independently verified original video end; these are annotation spans only.",
            "Shuffled upstream train/val rows are merged, not used as development/evaluation splits.",
            "No images or videos are required or created; labels do not validate real detector performance.",
            "Frame-quantized bounce runs use midpoint references and cannot establish physical subframe accuracy.",
        ],
    }
    return _write_prepared(output, prepared, metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare synthetic stress cases or real public annotation suffixes.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes-per-split", type=int)
    parser.add_argument("--public-labels-dir", type=Path)
    parser.add_argument("--split", choices=("dev", "eval"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.public_labels_dir is not None:
        if args.split is None:
            parser.error("--public-labels-dir requires --split")
        if args.scenes_per_split is not None:
            parser.error("--scenes-per-split is only for synthetic preparation")
        manifest = prepare_public_annotations(args.public_labels_dir, args.output, args.split, args.limit)
        metadata = json.loads((manifest.parent / "metadata.json").read_text(encoding="utf-8"))
        for excluded in metadata["excluded_clips"]:
            print(f"Excluded {excluded['original_clip']}: {excluded['reason']} "
                  f"({excluded['invalid_status_rows']}/{excluded['observed_rows']} rows)")
        print(f"Retained {len(metadata['cases'])} complete annotation suffixes; "
              f"eligible before limit: {metadata['eligible_clips_before_limit']}")
    else:
        if args.split is not None or args.limit is not None:
            parser.error("--split and --limit require --public-labels-dir")
        manifest = prepare_benchmark(args.output, 1 if args.scenes_per_split is None else args.scenes_per_split)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
