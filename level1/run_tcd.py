from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import get, load_config, resolve_path
from .court_model import FAR_KEYPOINTS, KEYPOINTS, NEAR_KEYPOINTS, CourtModel
from .report import md_table, pct, read_rows, stats_row, write_csv
from .run import process_image
from .validate import is_success, keypoint_errors

_CFG: dict[str, Any] | None = None


# Loads the config once per worker with debug images and uncertainty turned off
def _init_worker(config: str | None) -> None:
    global _CFG
    cv2.setNumThreads(1)
    _CFG = load_config(config)
    _CFG["debug"] = False
    _CFG["unc"]["enabled"] = False


# Runs single image mode on one labeled TCD image and returns its metrics row
def run_one(item: dict[str, Any]) -> dict[str, Any]:
    cfg = _CFG
    img = cv2.imread(str(resolve_path(cfg, "tcd_root") / "images" / f"{item['id']}.png"))
    if img is None:
        return {"image_id": item["id"], "status": "unreadable", "success": False}
    t0 = time.perf_counter()
    r = process_image(img, item["id"], cfg).result
    dt = time.perf_counter() - t0
    v = r.validation or {}
    par = v.get("parallelism_deg") or {}
    row: dict[str, Any] = {
        "image_id": item["id"], "status": r.status, "success": is_success(r, cfg), "n_inliers": len(r.inlier_ids),
        "reproj_rms_px": v.get("reproj_rms_px"), "parallel_baselines_deg": par.get("baselines"),
        "parallel_sidelines_deg": par.get("sidelines"), "aspect_error_pct": v.get("aspect_error_pct"),
    }
    lab = np.asarray(item["kps"], dtype=np.float64)
    size = (img.shape[1], img.shape[0])
    if r.H_court2img is not None and np.all(np.isfinite(r.H_court2img)):
        e = keypoint_errors(r.H_court2img, lab, CourtModel.from_config(cfg).centerline_keypoints(), size)
        e_edge = keypoint_errors(r.H_court2img, lab, KEYPOINTS, size)
    else:
        e = e_edge = np.full(14, np.nan)
    with np.errstate(all="ignore"):
        row["kp_mean_px"] = float(np.nanmean(e)) if np.isfinite(e).any() else None
        row["kp_max_px"] = float(np.nanmax(e)) if np.isfinite(e).any() else None
        row["kp_edge_mean_px"] = float(np.nanmean(e_edge)) if np.isfinite(e_edge).any() else None
    for k in range(14):
        row[f"kp{k + 1}_px"] = None if not np.isfinite(e[k]) else float(e[k])
    row["time_s"] = dt
    return row


# Pools the per keypoint errors of the given rows and keypoint IDs
def pooled(rows: list[dict[str, Any]], ids: tuple[int, ...] | range) -> list[float]:
    return [r[f"kp{k}_px"] for r in rows for k in ids if r.get(f"kp{k}_px") is not None]


# Writes the markdown summary with keypoint error and success rate and parallelism against their targets
def write_summary(rows: list[dict[str, Any]], split: str, path: Path) -> Path:
    n = len(rows)
    acc = [r for r in rows if r["status"] in ("ok", "low_confidence")]
    ok = [r for r in rows if r["success"]]
    conf = [r for r in rows if r["status"] == "ok"]
    allk = pooled(acc, range(1, 15))
    okk = pooled(conf, range(1, 15))
    under5 = [r["kp_mean_px"] < 5 for r in conf if r["kp_mean_px"] is not None]
    par = [a for r in acc for a in (r["parallel_baselines_deg"], r["parallel_sidelines_deg"]) if a is not None]
    L = [f"# Level 1 TCD evaluation on the {split} split\n"]
    L.append(f"Images {n}  status " + "  ".join(f"{k} {v}" for k, v in sorted(Counter(r['status'] for r in rows).items())) + "\n")
    L.append("## Targets\n")
    L.append(md_table(["requirement", "measured", "target", "goal"], [
        ["mean keypoint error px on accepted images", float(np.mean(allk)) if allk else None, "5", "3"],
        ["mean keypoint error px on images with status ok", float(np.mean(okk)) if okk else None, "5", "3"],
        ["success rate", pct(len(ok), n), "85%", "95%"],
        ["median parallelism deg", float(np.median(par)) if par else None, "0.5", "0.25"],
    ]) + "\n")
    L.append(f"Images with status ok whose mean keypoint error is under 5 px {pct(sum(under5), len(under5))}\n")
    L.append("## Keypoint error in px on accepted images\n")
    L.append("Errors use visible labels only and model keypoints sit on line centerlines\n")
    L.append("The outer edge row uses the nominal outer edge corners instead and shows the systematic offset of half a line width\n")
    rws = [stats_row("all", allk), stats_row("all with status ok", okk), stats_row("near court", pooled(acc, NEAR_KEYPOINTS)),
           stats_row("far court", pooled(acc, FAR_KEYPOINTS)),
           stats_row("per image mean", (r["kp_mean_px"] for r in acc)),
           stats_row("per image mean with outer edge model", (r["kp_edge_mean_px"] for r in acc))]
    rws += [stats_row(f"keypoint {k}", pooled(acc, (k,))) for k in range(1, 15)]
    L.append(md_table(["group", "n", "mean", "median", "p90", "max"], rws) + "\n")
    L.append("## Validation metrics of accepted images\n")
    rws = [stats_row("reprojection RMS px", (r["reproj_rms_px"] for r in acc)),
           stats_row("baselines parallelism deg", (r["parallel_baselines_deg"] for r in acc)),
           stats_row("sidelines parallelism deg", (r["parallel_sidelines_deg"] for r in acc)),
           stats_row("aspect error percent", (r["aspect_error_pct"] for r in acc)),
           stats_row("inliers", (r["n_inliers"] for r in acc)),
           stats_row("time per image s", (r.get("time_s") for r in rows))]
    L.append(md_table(["metric", "n", "mean", "median", "p90", "max"], rws) + "\n")
    L.append("## Worst accepted images\n")
    worst = sorted((r for r in acc if r["kp_mean_px"] is not None), key=lambda r: -r["kp_mean_px"])[:10]
    L.append(md_table(["image", "status", "inliers", "mean px", "max px"],
                      [[r["image_id"], r["status"], r["n_inliers"], r["kp_mean_px"], r["kp_max_px"]] for r in worst], 1) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))
    return path


# Command line that runs single image mode over a TCD split and writes metrics and a summary
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Level 1 single image mode over a TCD split and score the keypoints")
    ap.add_argument("--split", default="val", choices=("train", "val"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N images")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summary-only", action="store_true", help="rebuild the summary from the saved metrics without running")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    eval_dir = resolve_path(cfg, "outputs_dir") / "eval" / "tcd"
    if args.summary_only:
        s = write_summary(read_rows(eval_dir / f"metrics_{args.split}.csv"), args.split, eval_dir / f"summary_{args.split}.md")
        print(f"summary written to {s}")
        return 0
    items = json.loads((resolve_path(cfg, "tcd_root") / f"data_{args.split}.json").read_text())
    items = items[: args.limit] if args.limit else items
    rows = []
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init_worker, initargs=(args.config,)) as pool:
        for i, row in enumerate(pool.imap(run_one, items, chunksize=4), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(items):
                print(f"{i} of {len(items)}  {time.perf_counter() - t0:.0f} s", flush=True)
    write_csv(rows, eval_dir / f"metrics_{args.split}.csv")
    s = write_summary(rows, args.split, eval_dir / f"summary_{args.split}.md")
    print(f"metrics and summary written to {s.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
