from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from .config import get, load_config, resolve_path
from .court_model import BOUNDARY_NAMES, CourtModel
from .homography import apply_homography, dlt_homography
from .io_schema import Level1Result
from .parallax import boundary_shift_cm, focal_candidates
from .report import describe, pct, read_rows, text_table
from .run import process_image
from .synth import sample_camera
from .uncertainty import UncertaintyMap

SLIDE_W, SLIDE_H = 13.33, 7.5
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
EXAMPLE_GAMES = ("game1", "game2", "game6", "game8", "game7", "game10")
PIPELINE_CLIP = "game10_Clip1"
FAILURES = (("game4_Clip1", "Worn clay lines and a fit the gates reject"), ("game5_Clip4", "Squashed fit accepted as ok"),
            ("BPasJyL7TQA_50", "TCD wrong fit accepted as ok"))
LINE_LABELS = {"far_baseline": "Far baseline", "near_baseline": "Near baseline", "left_singles": "Left sideline",
               "right_singles": "Right sideline"}


# Applies slide sized fonts and recessive axes to every figure
def set_style() -> None:
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "legend.fontsize": 12, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "savefig.dpi": 150,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})


# Reads an image file as RGB
def rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"missing image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# Turns a portrait rectified court so the far baseline is on the left
def landscape(img: np.ndarray) -> np.ndarray:
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


# Draws the projected court model with lines thick enough to read on a slide
def slide_overlay(img: np.ndarray, H_c2i: np.ndarray | None, color: tuple[int, int, int] = (255, 220, 0),
                  thickness: int = 3) -> np.ndarray:
    out = img.copy()
    if H_c2i is None:
        return out
    model = CourtModel()
    for l in model.lines(on_plane_only=True):
        p = apply_homography(H_c2i, model.centerline(l.name))
        if np.all(np.isfinite(p)) and np.abs(p).max() < 1e5:
            cv2.line(out, tuple(map(int, np.round(p[0]))), tuple(map(int, np.round(p[1]))), color, thickness, cv2.LINE_AA)
    return out


# Shows an image in an axis without ticks and with a title
def show(ax: Any, img: np.ndarray, title: str, cmap: str | None = None) -> None:
    ax.imshow(img, cmap=cmap)
    ax.set_title(title, loc="left", fontsize=14)
    ax.axis("off")


# Draws the perpendicular sigma map in the same landscape orientation as the rotated rectified view
def draw_sigma_map(ax: Any, fig: Any, umap: UncertaintyMap, title: str) -> None:
    ext = (umap.ys[0], umap.ys[-1], umap.xs[0], umap.xs[-1])
    im = ax.imshow(umap.perp_cm.T, origin="lower", extent=ext, cmap="Blues", vmin=0.0, interpolation="bilinear",
                   aspect="equal")
    for l in CourtModel().lines(on_plane_only=True):
        ax.plot([l.p0[1], l.p1[1]], [l.p0[0], l.p1[0]], color=INK2, lw=0.8)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=14)
    ax.axis("off")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("cm", fontsize=12)
    cb.outline.set_visible(False)


# Adds an arrow between two points in figure coordinates
def arrow(fig: Any, a: tuple[float, float], b: tuple[float, float], style: str = "arc3") -> None:
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, lw=1.6,
                                   color=INK2, connectionstyle=style))


# Pipeline figure with real intermediate images of one clip from input frame to the uncertainty map
def fig_pipeline(cfg: dict[str, Any], out: Path, sid: str = PIPELINE_CLIP) -> Path:
    root = resolve_path(cfg, "outputs_dir")
    dbg = root / "debug" / sid
    game, clip = sid.split("_", 1)
    frames = sorted((resolve_path(cfg, "tracknet_root") / game / clip).glob("*.jpg"))
    panels = [("1  Input frame", rgb(frames[0])), ("2  Median background", rgb(dbg / "01_background.png")),
              ("3  Line pixel mask", rgb(dbg / "02_mask.png")), ("4  Lines in two families", rgb(dbg / "03_lines.png")),
              ("5  Line intersections", rgb(dbg / "04_keypoints.png")),
              ("6  Court model fit by RANSAC", rgb(dbg / "06_model_overlay.png")),
              ("7  Rectified top down view", landscape(rgb(root / f"{sid}_rectified.png")))]
    fig = plt.figure(figsize=(SLIDE_W, 5.6))
    gap, left = 0.035, 0.01
    w = (1 - 2 * left - 3 * gap) / 4
    h = w * SLIDE_W / 5.6 * 9 / 16
    rows = (0.93 - h, 0.47 - h)
    rects = [(left + c * (w + gap), rows[r], w, h) for r in range(2) for c in range(4)]
    for (title, img), rect in zip(panels, rects):
        show(fig.add_axes(rect), img, title, cmap="gray" if img.ndim == 2 else None)
    draw_sigma_map(fig.add_axes(rects[7]), fig, UncertaintyMap.load(root / f"{sid}_uncertainty.npz"),
                   "8  Perpendicular sigma")
    for r in range(2):
        for c in range(3):
            x0, y0, _, _ = rects[r * 4 + c]
            arrow(fig, (x0 + w + 0.004, y0 + h / 2), (x0 + w + gap - 0.004, y0 + h / 2))
    a, b = rects[3], rects[4]
    arrow(fig, (a[0] + w / 2, a[1] - 0.01), (b[0] + w / 2, b[1] + h + 0.06), "arc,angleA=-90,angleB=90,armA=25,armB=25,rad=8")
    path = out / "fig_pipeline.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Best successful clip of a game by inlier count then reprojection RMS
def best_clip(rows: list[dict[str, Any]], game: str) -> dict[str, Any] | None:
    ok = [r for r in rows if r["game"] == game and r["success"]]
    return min(ok, key=lambda r: (-r["n_inliers"], r["reproj_rms_px"]), default=None)


# Grid of model overlays above their rectified views across surfaces and lighting
def fig_examples(cfg: dict[str, Any], rows: list[dict[str, Any]], out: Path) -> Path:
    root = resolve_path(cfg, "outputs_dir")
    picks = [r for r in (best_clip(rows, g) for g in EXAMPLE_GAMES) if r is not None]
    fig, axes = plt.subplots(2, len(picks), figsize=(SLIDE_W, 2.85),
                             gridspec_kw={"hspace": 0.04, "wspace": 0.04, "height_ratios": [9 / 16, 649 / 1289]})
    for c, r in enumerate(picks):
        res = Level1Result.load(root / f"{r['clip_id']}.json")
        bg = rgb(root / "debug" / r["clip_id"] / "01_background.png")
        show(axes[0, c], slide_overlay(bg, res.H_court2img), f"{r['surface']} {r['lighting']}")
        show(axes[1, c], landscape(rgb(root / f"{r['clip_id']}_rectified.png")), "")
    path = out / "fig_examples.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Three failure cases with the fitted model drawn where a fit exists
def fig_failures(cfg: dict[str, Any], out: Path) -> Path:
    root = resolve_path(cfg, "outputs_dir")
    fig, axes = plt.subplots(1, len(FAILURES), figsize=(SLIDE_W, 3.0), gridspec_kw={"wspace": 0.04})
    for ax, (sid, caption) in zip(axes, FAILURES):
        if (root / f"{sid}.json").exists():
            res = Level1Result.load(root / f"{sid}.json")
            img = rgb(root / "debug" / sid / ("01_background.png" if res.H_court2img is not None else "03_lines.png"))
            img = slide_overlay(img, res.H_court2img, (255, 60, 60))
        else:
            src = cv2.imread(str(resolve_path(cfg, "tcd_root") / "images" / f"{sid}.png"))
            c2 = dict(cfg, debug=False, unc=dict(cfg["unc"], enabled=False))
            img = slide_overlay(cv2.cvtColor(src, cv2.COLOR_BGR2RGB), process_image(src, sid, c2).result.H_court2img,
                                (255, 60, 60))
        show(ax, img, caption)
    path = out / "fig_failures.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Removes chart junk and adds a recessive horizontal grid
def clean_axes(ax: Any, grid_axis: str = "y") -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# Bar chart of the TrackNet success rate per game against the target
def fig_success(cfg: dict[str, Any], rows: list[dict[str, Any]], out: Path) -> Path:
    games = sorted({r["game"] for r in rows}, key=lambda g: int(g[4:]))
    n = [sum(r["game"] == g for r in rows) for g in games]
    k = [sum(r["game"] == g and r["success"] for r in rows) for g in games]
    meta = get(cfg, "tracknet_games") or {}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(games))
    ax.bar(x, [100 * a / b for a, b in zip(k, n)], width=0.55, color=BLUE)
    ax.axhline(85, color=INK2, lw=1)
    ax.text(3.5, 86.5, "target 85%", ha="center", va="bottom", color=INK2, fontsize=12)
    for i, (a, b) in enumerate(zip(k, n)):
        if a < b * 0.85:
            ax.text(i, 100 * a / b + 2, f"{a} of {b}", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x, [f"{g[4:]}\n{meta.get(g, {}).get('surface', '')}" for g in games])
    ax.set_xlabel("TrackNet game")
    ax.set_ylim(0, 105)
    ax.set_ylabel("clips fitted automatically %")
    ax.set_title(f"Automatic success {pct(sum(k), sum(n))} of {sum(n)} clips", loc="left")
    clean_axes(ax)
    path = out / "fig_tracknet_success.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Cumulative distribution of the per image keypoint error on TCD images with status ok
def fig_tcd_cdf(rows: list[dict[str, Any]], out: Path) -> Path:
    e = np.sort([r["kp_mean_px"] for r in rows if r["status"] == "ok" and r["kp_mean_px"] is not None])
    y = 100 * np.arange(1, len(e) + 1) / len(e)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(e, y, color=BLUE, lw=2)
    for t in (3, 5):
        f = 100 * np.mean(e < t)
        ax.axvline(t, color=INK2, lw=1)
        ax.text(t + 0.15, f - 14 if t == 3 else f - 26, f"{f:.0f}% under {t} px", color=INK, fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 101)
    ax.set_xlabel("mean keypoint error per image px")
    ax.set_ylabel("images %")
    ax.set_title(f"TCD val keypoint error on {len(e)} images", loc="left")
    clean_axes(ax, "both")
    path = out / "fig_tcd_error_cdf.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Grouped bars per boundary line comparing the 2 sigma calibration uncertainty with the ball height shift
def fig_error_budget(budget: dict[str, dict[str, float]], out: Path) -> Path:
    series = (("auto_2sigma", "automatic H 2 sigma", BLUE), ("manual_2sigma", "manual H 2 sigma", ORANGE),
              ("center_shift", "ball center height shift", AQUA))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(BOUNDARY_NAMES))
    w = 0.26
    for i, (key, label, color) in enumerate(series):
        v = [budget[n][key] for n in BOUNDARY_NAMES]
        ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=color, label=label)
        if key == "center_shift":
            ax.text(x[0] + (i - 1) * w, v[0] + 0.4, f"{v[0]:.0f}", ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x, [LINE_LABELS[n].replace(" ", "\n") for n in BOUNDARY_NAMES])
    ax.set_ylabel("cm perpendicular to the line")
    ax.set_title("Median error budget at each line", loc="left")
    ax.legend(frameon=False, loc="upper right")
    clean_axes(ax)
    path = out / "fig_error_budget.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Ball height shift and focal length candidates on every successful TrackNet clip
def tracknet_geometry(cfg: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root = resolve_path(cfg, "outputs_dir")
    out = []
    for r in (r for r in rows if r["success"]):
        res = Level1Result.load(root / f"{r['clip_id']}.json")
        f_orth, f_eq = focal_candidates(res.H_court2img, res.image_size)
        g = {"clip_id": r["clip_id"], "game": r["game"], "f_orth": f_orth, "f_eq": f_eq}
        for name, d in boundary_shift_cm(res.H_court2img).items():
            g.update({f"{k}_{name}": v for k, v in d.items()})
        out.append(g)
    return out


# Relative focal length error of both constraints on synthetic cameras after keypoint noise
def focal_noise_study(cfg: dict[str, Any], sigma_px: float, n_cams: int = 40, reps: int = 10, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    model = CourtModel().centerline_keypoints()
    size = tuple(get(cfg, "image_size"))
    err: dict[str, list[float]] = {"orth": [], "eq": []}
    invalid = {"orth": 0, "eq": 0}
    for _ in range(n_cams):
        cam = sample_camera(rng, cfg)
        uv = apply_homography(cam.H_court2img, model)
        for _ in range(reps):
            f = dict(zip(("orth", "eq"), focal_candidates(dlt_homography(model, uv + rng.normal(0, sigma_px, uv.shape)), size)))
            for k, v in f.items():
                if np.isfinite(v):
                    err[k].append(100 * abs(v / cam.f_px - 1))
                else:
                    invalid[k] += 1
    n = n_cams * reps
    return {k: {"invalid_pct": 100 * invalid[k] / n, **describe(err[k])} for k in err}


# Median per line budget of auto and manual 2 sigma and the ball height shifts
def error_budget(cfg: dict[str, Any], rows: list[dict[str, Any]], geo: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    k = float(get(cfg, "unc.k_sigma"))
    succ = [r for r in rows if r["success"]]
    out = {}
    for n in BOUNDARY_NAMES:
        out[n] = {"auto_2sigma": k * describe(r[f"sigma_perp_mean_{n}_cm"] for r in succ)["median"],
                  "manual_2sigma": k * describe(r.get(f"manual_sigma_perp_mean_{n}_cm") for r in rows)["median"],
                  "center_shift": describe(g[f"center_perp_mean_{n}"] for g in geo)["median"],
                  "center_shift_max": describe(g[f"center_perp_max_{n}"] for g in geo)["max"],
                  "bottom_shift": describe(g[f"bottom_perp_mean_{n}"] for g in geo)["median"],
                  "elevation_deg": describe(g[f"elevation_deg_{n}"] for g in geo)["median"]}
    return out


# Writes the headline numbers for the Level 1 slides as plain text tables
def write_numbers(cfg: dict[str, Any], tn: list[dict[str, Any]], tcd: list[dict[str, Any]], budget: dict[str, Any],
                  geo: list[dict[str, Any]], focal: dict[str, Any], sigma_px: float, path: Path) -> Path:
    ok = [r for r in tcd if r["status"] == "ok"]
    acc = [r for r in tcd if r["status"] in ("ok", "low_confidence")]
    ek = [r[f"kp{i}_px"] for r in ok for i in range(1, 15) if r.get(f"kp{i}_px") is not None]
    par = [a for r in acc for a in (r["parallel_baselines_deg"], r["parallel_sidelines_deg"]) if a is not None]
    vm = describe(r["vs_manual_mean_cm"] for r in tn if r["success"])
    L = ["LEVEL 1 HEADLINE NUMBERS\n", "TCD VAL SINGLE IMAGES\n"]
    L.append(text_table(["metric", "measured", "target", "goal"], [
        ["images", len(tcd), "-", "-"],
        ["success rate", pct(sum(r["success"] for r in tcd), len(tcd)), "85%", "95%"],
        ["mean keypoint error px on status ok", float(np.mean(ek)), "5", "3"],
        ["median keypoint error px on status ok", float(np.median(ek)), "-", "-"],
        ["median parallelism deg", float(np.median(par)), "0.5", "0.25"],
        ["mean time per image s", describe(r["time_s"] for r in tcd)["mean"], "-", "-"]]) + "\n")
    L.append("TRACKNET CLIPS\n")
    L.append(text_table(["metric", "value"], [
        ["clips", len(tn)], ["automatic success", pct(sum(r["success"] for r in tn), len(tn))],
        ["success without games 4 and 5", pct(sum(r["success"] for r in tn if r["game"] not in ("game4", "game5")),
                                               sum(r["game"] not in ("game4", "game5") for r in tn))],
        ["median agreement with manual H cm", vm["median"]], ["worst agreement with manual H cm", vm["max"]],
        ["clips compared with manual H", vm["n"]]], 1) + "\n")
    L.append("ERROR BUDGET PERPENDICULAR TO EACH LINE IN CM\n")
    L.append("Medians over successful clips except the worst column\n")
    L.append(text_table(["line", "auto 2 sigma", "manual 2 sigma", "ball center shift", "worst ball center shift",
                       "lowest blob pixel shift", "ray elevation deg"],
                      [[LINE_LABELS[n], b["auto_2sigma"], b["manual_2sigma"], b["center_shift"], b["center_shift_max"],
                        b["bottom_shift"], b["elevation_deg"]] for n, b in budget.items()], 1) + "\n")
    L.append("FOCAL LENGTH FROM H\n")
    L.append(f"Synthetic cameras with {sigma_px} px keypoint noise\n")
    L.append(text_table(["constraint", "no real solution %", "median error %", "p90 error %"],
                      [[k, v["invalid_pct"], v["median"], v["p90"]] for k, v in focal.items()], 1) + "\n")
    rows = []
    for g in sorted({x["game"] for x in geo}, key=lambda s: int(s[4:])):
        fe = [x["f_eq"] for x in geo if x["game"] == g and np.isfinite(x["f_eq"])]
        fo = [x for x in geo if x["game"] == g]
        rows.append([g, len(fo), sum(not np.isfinite(x["f_orth"]) for x in fo), float(np.median(fe)) if fe else None,
                     100 * (max(fe) - min(fe)) / np.median(fe) if len(fe) > 1 else None])
    L.append("Successful TrackNet clips\n")
    L.append(text_table(["game", "clips", "orthogonality without solution", "equal norm f px median", "equal norm spread %"],
                      rows, 1) + "\n")
    path.write_text("\n".join(L))
    return path


# Command line that builds the Level 1 slide figures and headline numbers from saved evaluation outputs
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Level 1 slide figures and headline numbers")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_style()
    root = resolve_path(cfg, "outputs_dir")
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    tn = read_rows(root / "eval" / "tracknet" / "metrics.csv")
    tcd = read_rows(root / "eval" / "tcd" / "metrics_val.csv")
    geo = tracknet_geometry(cfg, tn)
    budget = error_budget(cfg, tn, geo)
    sigma = float(get(cfg, "unc.sigma_px_min"))
    paths = [fig_pipeline(cfg, out), fig_examples(cfg, tn, out), fig_failures(cfg, out), fig_success(cfg, tn, out),
             fig_tcd_cdf(tcd, out), fig_error_budget(budget, out),
             write_numbers(cfg, tn, tcd, budget, geo, focal_noise_study(cfg, sigma), sigma, out / "numbers.txt")]
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
