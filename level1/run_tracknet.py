from __future__ import annotations

import argparse
import itertools
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .annotate_corners import clip_id_for, clips_for_games, parse_games
from .config import get, load_config, resolve_path
from .court_model import BOUNDARY_NAMES
from .io_schema import Level1Result
from .report import describe, md_table, pct, read_rows, stats_row, write_csv
from .run import load_input, load_manual, manual_uncertainty, process_image, save_outputs
from .validate import boundary_error_cm, is_success


# Runs one clip and returns its metrics row together with the homography used
def run_clip(clip: Path, cfg: dict[str, Any], out_dir: Path, debug: bool) -> tuple[dict[str, Any], Any]:
    sid = clip_id_for(clip)
    game = clip.parent.name
    meta = (get(cfg, "tracknet_games") or {}).get(game, {})
    debug_dir = out_dir / "debug" / sid if debug else None
    t0 = time.perf_counter()
    img, static = load_input(clip, cfg, debug_dir)
    manual = load_manual(sid, None, cfg)
    run = process_image(img, sid, cfg, static, manual, debug_dir)
    dt = time.perf_counter() - t0
    save_outputs(run, out_dir)
    r = run.result
    v = r.validation or {}
    par = v.get("parallelism_deg") or {}
    vm = v.get("vs_manual_cm") or {}
    row: dict[str, Any] = {
        "clip_id": sid, "game": game, "surface": meta.get("surface"), "lighting": meta.get("lighting"),
        "source": r.source, "status": r.status, "success": is_success(r, cfg), "has_manual": manual is not None,
        "n_inliers": len(r.inlier_ids) if r.source == "auto" else None, "reproj_rms_px": v.get("reproj_rms_px"),
        "parallel_baselines_deg": par.get("baselines"), "parallel_sidelines_deg": par.get("sidelines"),
        "aspect_error_pct": v.get("aspect_error_pct"), "vs_manual_mean_cm": vm.get("mean"), "vs_manual_max_cm": vm.get("max"),
    }
    for n in BOUNDARY_NAMES:
        row[f"vs_manual_{n}_cm"] = (vm.get("per_line") or {}).get(n)
    if run.unc_map is not None:
        row["sigma_px_auto" if r.source == "auto" else "sigma_px_used"] = run.unc_map.sigma_px
        pm = run.unc_map.perp_max()
        for n, s in run.unc_map.summary().items():
            row[f"sigma_perp_mean_{n}_cm"] = s["perp_mean"]
            row[f"sigma_perp_max_{n}_cm"] = pm[n]
    if manual is not None and get(cfg, "unc.enabled"):
        mu = manual_uncertainty(manual, cfg)
        pm = mu.perp_max()
        for n, s in mu.summary().items():
            row[f"manual_sigma_perp_mean_{n}_cm"] = s["perp_mean"]
            row[f"manual_sigma_perp_max_{n}_cm"] = pm[n]
    row["time_s"] = dt
    return row, (r.H_img2court if row["success"] else None)


# Mean and max pairwise difference in cm between the accepted homographies of the clips of one game
def game_spread(Hs: list[np.ndarray]) -> tuple[float | None, float | None]:
    d = [boundary_error_cm(a, np.linalg.inv(b))["mean"] for a, b in itertools.combinations(Hs, 2)]
    return (float(np.mean(d)), float(np.max(d))) if d else (None, None)


# Writes the markdown summary with success rates and agreement with the manual homography and uncertainty tables
def write_summary(rows: list[dict[str, Any]], spreads: dict[str, tuple], cfg: dict[str, Any], path: Path) -> Path:
    n = len(rows)
    ok = [r for r in rows if r["success"]]
    acc = [r for r in rows if r["source"] == "auto" and r["status"] != "auto_failed"]
    cmp_ = [r for r in acc if r["vs_manual_mean_cm"] is not None]
    k = float(get(cfg, "unc.k_sigma"))
    L = []
    L.append("# Level 1 TrackNet evaluation\n")
    L.append(f"Clips {n}  accepted automatically {len(acc)}  success {len(ok)} rate {pct(len(ok), n)}  "
             f"manual fallback {sum(r['source'] == 'manual' for r in rows)}  "
             f"failed with no manual {sum(r['source'] == 'auto' and r['status'] == 'auto_failed' for r in rows)}\n")
    L.append("Success means the automatic fit was accepted and passes the gates on reprojection RMS and parallelism and aspect\n")

    L.append("## Success rate by group\n")
    grp = []
    for key in ("surface", "lighting"):
        for val in sorted({str(r[key]) for r in rows}):
            g = [r for r in rows if str(r[key]) == val]
            grp.append([key, val, len(g), sum(r["success"] for r in g), pct(sum(r["success"] for r in g), len(g))])
    L.append(md_table(["group", "value", "clips", "success", "rate"], grp) + "\n")

    L.append("## Per game\n")
    gr = []
    for game in sorted({r["game"] for r in rows}, key=lambda s: int(s[4:])):
        g = [r for r in rows if r["game"] == game]
        vm = describe(r["vs_manual_mean_cm"] for r in g)
        sm, sx = spreads.get(game, (None, None))
        gr.append([game, g[0]["surface"], len(g), sum(r["success"] for r in g), vm["median"], vm["max"], sm, sx])
    L.append(md_table(["game", "surface", "clips", "success", "vs manual median cm", "vs manual worst cm",
                       "clip to clip spread mean cm", "spread max cm"], gr, 1) + "\n")
    L.append("Clip to clip spread is the mean difference along the boundary lines between the accepted homographies of different clips "
             "of the same game and includes real camera motion between clips\n")

    L.append("## Agreement with the manual homography\n")
    L.append(f"Clips with both an accepted automatic fit and a manual annotation {len(cmp_)}\n")
    rws = [stats_row("court grid mean", (r["vs_manual_mean_cm"] for r in cmp_)),
           stats_row("court grid max", (r["vs_manual_max_cm"] for r in cmp_))]
    rws += [stats_row(n, (r[f"vs_manual_{n}_cm"] for r in cmp_)) for n in BOUNDARY_NAMES]
    L.append(md_table(["cm", "clips", "mean", "median", "p90", "max"], rws, 1) + "\n")

    L.append("## Validation metrics of accepted automatic fits\n")
    rws = [stats_row("reprojection RMS px", (r["reproj_rms_px"] for r in acc)),
           stats_row("baselines parallelism deg", (r["parallel_baselines_deg"] for r in acc)),
           stats_row("sidelines parallelism deg", (r["parallel_sidelines_deg"] for r in acc)),
           stats_row("aspect error percent", (r["aspect_error_pct"] for r in acc)),
           stats_row("inliers", (r["n_inliers"] for r in acc)),
           stats_row("time per clip s", (r["time_s"] for r in rows))]
    L.append(md_table(["metric", "n", "mean", "median", "p90", "max"], rws) + "\n")

    L.append("## Court plane uncertainty perpendicular to each boundary line\n")
    L.append("Automatic columns cover successful clips only\n")
    L.append("Automatic fits use the pixel noise estimated from each fit and manual homographies use the measured click noise of "
             f"{float(get(cfg, 'unc.sigma_px_manual')):.2f} px\n")
    L.append("Values are 1 sigma in cm with the median over clips of the per line mean and the worst point over all clips\n")
    L.append(f"The suggested call threshold for Level 3 is {k:g} times sigma\n")
    rws = []
    for n in BOUNDARY_NAMES:
        a_mean = describe(r.get(f"sigma_perp_mean_{n}_cm") for r in ok)["median"]
        a_max = describe(r.get(f"sigma_perp_max_{n}_cm") for r in ok)["max"]
        m_mean = describe(r.get(f"manual_sigma_perp_mean_{n}_cm") for r in rows)["median"]
        m_max = describe(r.get(f"manual_sigma_perp_max_{n}_cm") for r in rows)["max"]
        rws.append([n, a_mean, a_max, k * a_max, m_mean, m_max, k * m_max])
    L.append(md_table(["line", "auto median", "auto worst", f"auto {k:g} sigma", "manual median", "manual worst",
                       f"manual {k:g} sigma"], rws, 1) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))
    return path


# Command line that runs every clip of the chosen TrackNet games and writes metrics and a summary
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Level 1 on TrackNet clips and compare with the manual homographies")
    ap.add_argument("--games", default="1-10", help="game numbers such as 7-10")
    ap.add_argument("--no-debug", action="store_true", help="skip the debug images")
    ap.add_argument("--summary-only", action="store_true", help="rebuild the summary from the saved metrics and results")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    out_dir = resolve_path(cfg, "outputs_dir")
    eval_dir = out_dir / "eval" / "tracknet"
    if args.summary_only:
        rows = read_rows(eval_dir / "metrics.csv")
        accepted: dict[str, list] = {}
        for r in rows:
            if r["success"]:
                accepted.setdefault(r["game"], []).append(Level1Result.load(out_dir / f"{r['clip_id']}.json").H_img2court)
        s = write_summary(rows, {g: game_spread(Hs) for g, Hs in accepted.items()}, cfg, eval_dir / "summary.md")
        print(f"summary written to {s}")
        return 0
    debug = bool(get(cfg, "debug")) and not args.no_debug
    clips = clips_for_games(resolve_path(cfg, "tracknet_root"), parse_games(args.games))
    rows, accepted = [], {}
    for i, clip in enumerate(clips, 1):
        row, H = run_clip(clip, cfg, out_dir, debug)
        rows.append(row)
        if H is not None:
            accepted.setdefault(row["game"], []).append(H)
        vm = row["vs_manual_mean_cm"]
        print(f"{i} of {len(clips)}  {row['clip_id']}  {row['source']} {row['status']}  success {row['success']}  "
              f"vs manual {'-' if vm is None else f'{vm:.1f} cm'}  {row['time_s']:.1f} s", flush=True)
    spreads = {g: game_spread(Hs) for g, Hs in accepted.items()}
    write_csv(rows, eval_dir / "metrics.csv")
    s = write_summary(rows, spreads, cfg, eval_dir / "summary.md")
    print(f"metrics and summary written to {s.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
