from __future__ import annotations

import argparse
import logging
import sys

from level1.annotate_corners import clip_id_for, clips_for_games, parse_games
from level1.background import list_frames

from .config import config_hash, get, load_config, load_splits, resolve_path
from .dataset import clips_for_game_names, load_labels
from .io_schema import track_from_labels

log = logging.getLogger(__name__)


# Command line that writes TrackNet labels in the Level 2 format so Level 3 can develop on ground truth
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export TrackNet ball labels as Level 2 track files")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--games", help="TrackNet game numbers such as 1-10")
    src.add_argument("--split", help="a split name from configs/splits.yaml")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    root = resolve_path(cfg, "tracknet_root")
    clips = (clips_for_games(root, parse_games(args.games)) if args.games
             else clips_for_game_names(root, load_splits()[args.split]))
    out = resolve_path(cfg, "outputs_dir") / "ground_truth"
    for c in clips:
        cid = clip_id_for(c)
        t = track_from_labels(cid, load_labels(c), get(cfg, "fps"), n_frames=len(list_frames(c)))
        t.config_hash = config_hash(cfg)
        t.save(out / f"{cid}.csv")
    print(f"wrote {len(clips)} ground truth tracks to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
