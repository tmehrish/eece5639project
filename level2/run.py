from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from level1.annotate_corners import clip_id_for, clips_for_games, parse_games

from .config import config_hash, get, git_commit, load_config, load_splits, resolve_path
from .court_prior import load_court_prior
from .dataset import clips_for_game_names, iter_frames, load_labels
from .detect import BallDetector
from .evaluate import detector_recall, evaluate_track, summarize
from .tracker import track_candidates
from .viz import draw_ball, write_video

log = logging.getLogger(__name__)


# Runs detection and tracking on one clip folder and writes its track file and optionally a video
def process_clip(clip_dir: Path, cfg: dict, use_court: bool, video: bool, evaluate: bool) -> dict | None:
    cid = clip_id_for(clip_dir)
    out_dir = resolve_path(cfg, "outputs_dir")
    t0 = time.perf_counter()
    frames = lambda: iter_frames(clip_dir)
    first = next(frames())
    prior = load_court_prior(cid, cfg, image_size=(first.shape[1], first.shape[0])) if use_court else None
    cands = BallDetector(cfg, prior).detect_clip(frames)
    track = track_candidates(cands, cid, cfg, court_prior=prior is not None,
                             config_hash=config_hash(cfg), git_commit=git_commit())
    path = track.save(out_dir / f"{cid}.csv")
    msg = f"{cid}  {len(cands)} frames  court prior {'on' if prior is not None else 'off'}  " \
          f"{time.perf_counter() - t0:.1f} s"
    res = None
    labels = load_labels(clip_dir) if (evaluate or video) and (clip_dir / "Label.csv").exists() else None
    if evaluate and labels is not None:
        tol = float(get(cfg, "eval.tol_px"))
        res = evaluate_track(track, labels, tol)
        res["det_recall"] = detector_recall(cands, labels, tol)
        res["mean_candidates"] = float(np.mean([len(c) for c in cands]))
        msg += f"  F1 {res['f1']:.3f}  det_recall {res['det_recall']:.3f}"
    print(msg)
    if video:
        lab = labels.set_index("frame") if labels is not None else None
        gt = lambda f: (lab.at[f, "x"], lab.at[f, "y"]) if lab is not None and f in lab.index else None
        roi = prior.roi_mask if prior is not None else None
        write_video((draw_ball(img, track, f, gt_xy=gt(f), roi=roi) for f, img in enumerate(frames())),
                    out_dir / "videos" / f"{cid}.mp4", float(get(cfg, "fps")))
    log.debug("wrote %s", path)
    return res


# Command line that tracks the ball in one clip or a set of games or a split
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Detect and track the ball and write Level 2 track files")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", type=Path, help="TrackNet clip folder")
    src.add_argument("--games", help="TrackNet game numbers such as 1-6")
    src.add_argument("--split", help="a split name from configs/splits.yaml")
    ap.add_argument("--method", choices=("median", "diff3", "mog2"), help="override the detector method")
    ap.add_argument("--no-court", action="store_true", help="ignore Level 1 results")
    ap.add_argument("--eval", action="store_true", help="score against Label.csv")
    ap.add_argument("--video", action="store_true", help="write overlay videos")
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.method:
        cfg["detector"]["method"] = args.method
    root = resolve_path(cfg, "tracknet_root")
    if args.clip:
        clips = [args.clip]
    elif args.games:
        clips = clips_for_games(root, parse_games(args.games))
    else:
        clips = clips_for_game_names(root, load_splits()[args.split])
    clips = clips[: args.limit] if args.limit else clips
    results = [r for c in clips if (r := process_clip(c, cfg, not args.no_court, args.video, args.eval))]
    if results:
        tag = (args.split or (f"games{args.games}" if args.games else clip_id_for(args.clip))).replace(",", "_")
        prior = "nocourt" if args.no_court else "court"
        table = summarize(results)
        path = resolve_path(cfg, "outputs_dir") / f"metrics_{tag}_{cfg['detector']['method']}_{prior}.csv"
        table.to_csv(path, index=False)
        a = table.iloc[-1]
        print(f"\nALL  F1 {a.f1:.3f}  P {a.precision:.3f}  R {a.recall:.3f}  mean err {a.mean_err_px:.2f} px  "
              f"interruptions {int(a.interruptions)}  det_recall {a.det_recall:.3f}\nmetrics written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
