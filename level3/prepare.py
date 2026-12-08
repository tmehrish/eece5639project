from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_manifest, prepare_demo, prepare_tracknet
from .io_schema import BounceReference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare separate Level 3 tracks and bounce references; no downloads")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="deterministic trajectory-only 3D projection examples")
    source.add_argument("--tracknet-root", type=Path, help="existing TrackNet root containing gameN folders")
    parser.add_argument("--output", required=True, type=Path, help="fresh output directory (never overwritten)")
    parser.add_argument("--split", choices=("dev", "eval"), help="required for TrackNet; use a separate output per split")
    parser.add_argument("--fps", type=float, default=30.0, help="TrackNet frame rate (default: 30)")
    parser.add_argument("--splits", type=Path, help="nested TrackNet split YAML (defaults to repository configs/splits.yaml)")
    parser.add_argument("--limit", type=int, help="positive maximum number of sorted TrackNet clips")
    args = parser.parse_args(argv)
    if args.demo:
        if args.split is not None or args.splits is not None or args.limit is not None or args.fps != 30.0:
            parser.error("--split, --splits, --limit and custom --fps apply only to --tracknet-root")
    elif args.split is None:
        parser.error("--split is required with --tracknet-root")
    try:
        manifest = (prepare_demo(args.output) if args.demo else
                    prepare_tracknet(args.tracknet_root, args.output, args.split, args.fps, args.splits, args.limit))
        cases = load_manifest(manifest)
        event_count = sum(len(BounceReference.load(case.reference).events) for case in cases if case.reference is not None)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"preparation failed: {exc}\n")
    print(f"Manifest: {manifest}")
    print(f"Clips: {len(cases)}; scene/game groups: {len({case.group_id for case in cases})}; reference events: {event_count}")
    if args.demo:
        print("Trajectory-only known projected 3D positions: no rendered video, occlusion, ball-detection or camera-estimation validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
