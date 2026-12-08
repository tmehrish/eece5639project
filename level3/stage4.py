from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from level1.config import config_hash, git_commit
from level2.api import load_ball_track

from .bounce import detect_bounces
from .config import load_config
from .data import load_manifest
from .diagnostics import diagnose_pair
from .evaluate import compare_methods
from .fit import detect_bounces_piecewise
from .integration import PairCase, align_pair, load_pair_manifest, save_pair_manifest
from .io_schema import BounceReference
from .overlay import write_pair_overlay
from .output import output_directory
from .track_input import track_frame_directory

CONDITIONS = ("reference_baseline", "reference_piecewise", "tracker_baseline", "tracker_piecewise")


def _fresh(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"refusing to overwrite nonempty output {path}; choose a fresh directory")


def _json(path: Path, payload) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _select(cases, split, clip_ids, limit):
    if split is None and len({case.split for case in cases}) > 1:
        raise ValueError("choose --split instead of pooling development and evaluation cases")
    selected = [case for case in cases if split is None or case.split == split]
    if clip_ids:
        requested = set(clip_ids)
        absent = requested - {case.clip_id for case in selected}
        if absent:
            raise ValueError(f"requested clips not present in selected split: {sorted(absent)}")
        selected = [case for case in selected if case.clip_id in requested]
    selected = sorted(selected, key=lambda case: case.clip_id)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("no selected paired cases")
    return selected


def _origin(metadata: dict, clip_id: str, explicit: int | None) -> tuple[int, dict]:
    matches = [row for row in metadata.get("cases", []) if row.get("clip_id") == clip_id]
    if len(matches) > 1:
        raise ValueError(f"duplicate original-frame metadata for {clip_id}")
    record = matches[0] if matches else {}
    recorded = record.get("original_start_frame")
    if explicit is not None and recorded is not None and explicit != recorded:
        raise ValueError(f"explicit oracle start disagrees with recorded original-frame anchor for {clip_id}")
    start = recorded if recorded is not None else explicit
    if type(start) is not int or start < 0:
        raise ValueError(f"{clip_id}: no original-frame anchor; supply --oracle-start-frame explicitly")
    return start, record


def _capture(args) -> int:
    _fresh(args.output)
    with output_directory(args.output) as output:
        cases = _select(load_manifest(args.oracle_manifest), args.split, args.clip_id, args.limit)
        metadata_path = args.oracle_manifest.parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        paired = []
        for case in cases:
            if case.reference is None:
                raise ValueError(f"{case.clip_id}: paired evaluation requires a separate event reference")
            oracle = load_ball_track(case.track)
            if oracle.clip_id != case.clip_id:
                raise ValueError("oracle track and manifest clip IDs disagree")
            allowed = ("ground_truth",) if args.domain == "real_video" else ("ground_truth", "synthetic")
            if oracle.source not in allowed:
                raise ValueError("oracle source is inconsistent with declared media domain")
            start, record = _origin(metadata, case.clip_id, args.oracle_start_frame)
            if "n_frames" in record and record["n_frames"] != len(oracle.df):
                raise ValueError("original-frame metadata length differs from oracle trajectory")
            if "original_end_frame" in record and record["original_end_frame"] != start + len(oracle.df) - 1:
                raise ValueError("original-frame metadata end differs from oracle trajectory")
            original_clip = record.get("original_clip")
            if original_clip is None:
                prefix = case.group_id + "_"
                if not case.clip_id.startswith(prefix):
                    raise ValueError("capture requires canonical group_clip ID or original_clip metadata")
                parts = (case.group_id, case.clip_id[len(prefix):])
            else:
                relative = Path(original_clip)
                if relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts:
                    raise ValueError("original_clip must be a safe game/clip relative path")
                parts = relative.parts
            if parts[0] != case.group_id or not all(part and part not in (".", "..") for part in parts):
                raise ValueError("source media group differs from the selected oracle group")
            frames_dir = args.frames_root.joinpath(*parts)
            court_path = args.court_results / f"{case.clip_id}.json" if args.court_results is not None else None
            artifact = track_frame_directory(
                frames_dir, output / "tracker" / case.clip_id,
                clip_id=case.clip_id, fps=oracle.fps, domain=args.domain,
                expected_image_size=tuple(args.image_size), config_path=args.level2_config,
                court_path=court_path, media_start_frame=args.media_start_frame)
            declaration = PairCase(
                case.clip_id, artifact.track_path.resolve(), case.track, case.reference,
                case.group_id, case.split, args.domain, artifact.media_start_frame, start,
                artifact.image_size, frames_dir=artifact.frames_dir,
                media_start_frame=artifact.media_start_frame, provenance=artifact.provenance_path.resolve())
            # Validate complete coverage/time without opening event labels or fabricating an intersection.
            align_pair(declaration, load_ball_track(artifact.track_path), oracle)
            paired.append(declaration)
            print(f"Captured {case.clip_id}: {artifact.n_frames} decoded frames; "
                  f"domain={args.domain}; original_start={artifact.media_start_frame}; "
                  f"court_prior={'explicit' if court_path is not None else 'off'}")
        save_pair_manifest(paired, output / "pairs.json")
    print(f"Paired manifest: {(args.output / 'pairs.json').resolve()}")
    return 0


def _provenance(case: PairCase, tracker) -> dict:
    if case.provenance is None:
        return {"verified_producer_record": False,
                "note": "External source=tracker CSV; media origin was declared, not independently certified."}
    record = json.loads(case.provenance.read_text())
    expected = {"clip_id": case.clip_id, "domain": case.domain, "source": "tracker",
                "media_start_frame": case.tracker_start_frame, "n_frames": len(tracker.df),
                "fps": tracker.fps}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"producer provenance {key} disagrees with paired input")
    if tuple(record.get("image_size", ())) != case.image_size:
        raise ValueError("producer image size disagrees with paired input")
    return {"verified_producer_record": True, "path": str(case.provenance),
            "config_hash": record.get("config_hash"), "git_commit": record.get("git_commit"),
            "note": "Producer metadata agrees with the CSV; domain/source authenticity still depends on original media provenance."}


def _number(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _write_report(output: Path, comparison: dict, cases: list[dict]) -> None:
    summaries = comparison["four_conditions"]["methods"]
    lines = ["# Stage 4 paired input evaluation", "",
             "Image-space event candidates, not physical contact verification or in/out calls.", "",
             "## Cases and original-frame alignment", "",
             "| Clip | Split | Domain | Original frame span | Measured tracker coverage | Correct-position recall |",
             "| --- | --- | --- | --- | ---: | ---: |"]
    for row in cases:
        alignment, quality = row["alignment"], row["diagnostics"]["tracking_quality"]
        lines.append(f"| {row['clip_id']} | {row['split']} | {row['domain']} | "
                     f"{alignment['original_start_frame']}–{alignment['original_end_frame']} | "
                     f"{_number(quality['raw_coverage'])} | {_number(quality['correct_position_recall'])} |")
    lines += ["", "## Fixed-parameter four-condition event results", "",
              "| Condition | TP | FP | FN | Precision | Recall | F1 | Clip prediction coverage |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, summary in summaries.items():
        lines.append(f"| {name} | {summary['tp']} | {summary['fp']} | {summary['fn']} | "
                     f"{_number(summary['precision'])} | {_number(summary['recall'])} | "
                     f"{_number(summary['f1'])} | {_number(summary['prediction_coverage'])} |")
    lines += ["", "Unknown positive clips retain false negatives. Per-clip coverage does not prove every event is observable.",
              "", "## Timing on common matched reference events", "",
              "| Comparison | Common events | First condition | Mean frame error | Second condition | Mean frame error |",
              "| --- | ---: | --- | ---: | --- | ---: |"]
    for axis in ("tracking_effect", "method_effect"):
        for name, report in comparison[axis].items():
            first, second = report["common_matched_timing"].items()
            lines.append(f"| {axis}:{name} | {report['n_common_matched_events']} | {first[0]} | "
                         f"{_number(first[1]['mean_error_frames'])} | {second[0]} | "
                         f"{_number(second[1]['mean_error_frames'])} |")
    lines += ["", "## Interpretation limits", "",
              "- Tracking errors are measured against available reference positions, not perfect physical ground truth.",
              "- Localization error means are conditional on paired raw detections; inspect missing observations and recall too.",
              "- Predicted positions are not counted as measured observations. Missing oracle positions remain unscored.",
              "- Reference-input failures cannot be blamed on tracking alone. Diagnostic flags are associations, not unique causes.",
              "- Labels and references are used only for the reference-input control and offline evaluation, never tracker inference.",
              "- Frame-level labels do not certify physical subframe precision; racket hits may remain false positives.",
              "- Synthetic-render input is reported as synthetic, not real-video evidence.",
              "", "See per-clip diagnostics, alignment and provenance JSON for evidence and candidate-level outcomes.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    with open(output / "four_way_metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", *next(iter(summaries.values())).keys()])
        writer.writeheader()
        writer.writerows({"condition": name, **summary} for name, summary in summaries.items())


def _evaluate(args) -> int:
    _fresh(args.output)
    with output_directory(args.output) as output:
        cases = _select(load_pair_manifest(args.pairs), args.split, args.clip_id, args.limit)
        settings = load_config(args.config)
        digest, revision = config_hash(asdict(settings)), git_commit()
        by_condition = {key: [] for key in CONDITIONS}
        references, case_reports = [], []
        for case in cases:
            tracker, oracle = load_ball_track(case.tracker), load_ball_track(case.oracle)
            producer = _provenance(case, tracker)
            pair = align_pair(case, tracker, oracle, args.timestamp_tolerance_sec)
            predicted = {}
            for prefix, track in (("reference", pair.oracle), ("tracker", pair.tracker)):
                predicted[f"{prefix}_baseline"] = detect_bounces(track, settings.baseline)
                predicted[f"{prefix}_piecewise"] = detect_bounces_piecewise(track, settings.fit)
            for result in predicted.values():
                result.config_hash, result.git_commit = digest, revision
            # Event answers are opened only after all four predictions are complete.
            reference = BounceReference.load(case.reference)
            diagnostics = diagnose_pair(
                pair, reference, predicted, window_frames=settings.fit.window_radius,
                position_tolerance_px=args.position_tolerance_px,
                event_tolerance_frames=settings.tolerance_frames)
            for name, result in predicted.items():
                by_condition[name].append(result)
                result.save(output / "predictions" / name / f"{case.clip_id}.json")
            _json(output / "alignment" / f"{case.clip_id}.json", pair.alignment)
            _json(output / "diagnostics" / f"{case.clip_id}.json", diagnostics)
            video = None
            if args.overlay:
                staged_video = write_pair_overlay(
                    pair, reference, predicted, output / "videos" / f"{case.clip_id}.mp4")
                video = args.output.resolve() / staged_video.relative_to(output)
            references.append(reference)
            row = {"clip_id": case.clip_id, "group_id": case.group_id, "split": case.split,
                   "domain": case.domain, "alignment": pair.alignment, "diagnostics": diagnostics,
                   "producer": producer, "overlay": str(video) if video is not None else None}
            case_reports.append(row)
            quality = diagnostics["tracking_quality"]
            print(f"{case.clip_id}: domain={case.domain}; original_frames="
                  f"{pair.alignment['original_start_frame']}..{pair.alignment['original_end_frame']}; "
                  f"raw_coverage={_number(quality['raw_coverage'])}; "
                  f"position_recall={_number(quality['correct_position_recall'])}")
        comparison = {
            "four_conditions": compare_methods(by_condition, references, settings.tolerance_frames),
            "tracking_effect": {
                method: compare_methods({key: by_condition[key] for key in (f"reference_{method}", f"tracker_{method}")},
                                        references, settings.tolerance_frames)
                for method in ("baseline", "piecewise")
            },
            "method_effect": {
                source: compare_methods({key: by_condition[key] for key in (f"{source}_baseline", f"{source}_piecewise")},
                                        references, settings.tolerance_frames)
                for source in ("reference", "tracker")
            },
            "interpretation": "Paired input changes expose tracking-chain sensitivity, not a unique causal loss decomposition.",
        }
        _json(output / "comparison.json", comparison)
        _json(output / "experiment.json", {
            "settings": asdict(settings), "config_hash": digest, "git_commit": revision,
            "timestamp_tolerance_sec": args.timestamp_tolerance_sec,
            "position_tolerance_px": args.position_tolerance_px,
            "cases": [{key: value for key, value in row.items() if key != "diagnostics"} for row in case_reports],
        })
        _write_report(output, comparison, case_reports)
    for condition, summary in comparison["four_conditions"]["methods"].items():
        print(f"{condition}: TP={summary['tp']} FP={summary['fp']} FN={summary['fn']} "
              f"F1={_number(summary['f1'])} coverage={_number(summary['prediction_coverage'])}")
    print(f"Report: {(args.output / 'report.md').resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 4: actual tracking input, frame alignment and paired event evidence")
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="run unchanged Level 2 inference on real or declared synthetic frames")
    capture.add_argument("--oracle-manifest", type=Path, required=True)
    capture.add_argument("--frames-root", type=Path, required=True)
    capture.add_argument("--domain", choices=("real_video", "synthetic_render"), required=True)
    capture.add_argument("--image-size", type=int, nargs=2, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    capture.add_argument("--oracle-start-frame", type=int, help="required if preparation metadata has no original-frame anchor")
    capture.add_argument("--media-start-frame", type=int, help="explicit original anchor for renamed/cropped frame files")
    capture.add_argument("--level2-config", type=Path)
    capture.add_argument("--court-results", type=Path, help="explicit Level 1 JSON directory; otherwise court prior is off")
    evaluate = commands.add_parser("evaluate", help="compare fixed algorithms on reference positions and actual tracker positions")
    evaluate.add_argument("--pairs", type=Path, required=True)
    evaluate.add_argument("--config", type=Path)
    evaluate.add_argument("--timestamp-tolerance-sec", type=float, default=0.002)
    evaluate.add_argument("--position-tolerance-px", type=float, default=5.0)
    evaluate.add_argument("--overlay", action="store_true")
    for command in (capture, evaluate):
        command.add_argument("--split", choices=("dev", "eval"))
        command.add_argument("--clip-id", action="append")
        command.add_argument("--limit", type=int)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return _capture(args) if args.command == "capture" else _evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
