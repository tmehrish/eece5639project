from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict
from pathlib import Path

from level1.config import config_hash, git_commit
from level2.api import load_ball_track

from .bounce import detect_bounces
from .config import load_config
from .data import load_manifest
from .evaluate import evaluate_result, summarize
from .io_schema import BounceReference


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2: detect image-space bounce candidates from raw Level 2 tracks")
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--track", type=Path, help="explicit Level 2 CSV path; no labels required")
    inputs.add_argument("--manifest", type=Path, help="manifest from level3.prepare")
    ap.add_argument("--reference", type=Path, help="separate reference JSON for single-track evaluation")
    ap.add_argument("--split", choices=("dev", "eval"), help="select manifest cases before loading tracks")
    ap.add_argument("--evaluate", action="store_true", help="evaluate manifest cases against separate references")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--output", type=Path, required=True, help="directory for predictions and optional metrics")
    args = ap.parse_args(argv)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        ap.error(f"refusing to overwrite nonempty output {args.output}; choose a fresh directory")
    if args.track and args.split:
        ap.error("--split requires --manifest")
    if args.manifest and args.reference:
        ap.error("--reference is for --track; manifests carry reference paths")
    if args.track and args.evaluate and not args.reference:
        ap.error("single-track evaluation requires --reference")
    settings = load_config(args.config)
    if args.manifest:
        cases = [c for c in load_manifest(args.manifest) if args.split is None or c.split == args.split]
        if not cases:
            ap.error("no cases selected by this manifest/split")
        jobs = [(c.track, c.reference if args.evaluate else None, c) for c in cases]
        if args.evaluate and any(reference is None for _, reference, _ in jobs):
            ap.error("evaluation requires a reference for every selected case")
    else:
        jobs = [(args.track, args.reference, None)]

    digest, revision = config_hash(asdict(settings)), git_commit()
    rows = []
    for track_path, reference_path, case in jobs:
        track = load_ball_track(track_path)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", track.clip_id):
            raise ValueError("clip_id must be a safe simple filename")
        if case is not None and track.clip_id != case.clip_id:
            raise ValueError(f"manifest clip_id {case.clip_id} does not match track {track.clip_id}")
        # Prediction is complete before reference annotations are opened.
        result = detect_bounces(track, settings.baseline)
        result.config_hash, result.git_commit = digest, revision
        if reference_path is not None:
            reference = BounceReference.load(reference_path)
            if case is not None and (reference.group_id != case.group_id or reference.split != case.split):
                raise ValueError("reference group/split does not match manifest")
            rows.append(evaluate_result(result, reference, settings.tolerance_frames))
        result.save(args.output / f"{track.clip_id}.json")
        event_frames = ",".join(f"{e.frame:g}" for e in result.events) or "-"
        print(f"{result.clip_id}: {result.status}; raw={result.n_detected}/{result.n_frames}; "
              f"candidate_frames={event_frames}; source={result.source}"
              + (f"; reason={result.reason}" if result.reason else ""))
    if rows:
        summary = summarize(rows)
        args.output.mkdir(parents=True, exist_ok=True)
        with open(args.output / "metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()} for row in rows)
        with open(args.output / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Event evaluation (not ball-localization recall): " + json.dumps(summary, allow_nan=False))
    print(f"Results: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
