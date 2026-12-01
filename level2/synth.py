from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from level1.court_model import COURT_LENGTH, SINGLES_OFFSET, SINGLES_WIDTH
from level1.homography import invert_homography
from level1.io_schema import Level1Result
from level1.synth import Camera, compose_frame, finish, render_court, sample_camera, sample_look, sample_people

from .config import get, load_config, load_level1_config, resolve_path

log = logging.getLogger(__name__)

G = 9.81
BALL_RADIUS_M = 0.0335
X_SL, X_SR = SINGLES_OFFSET, SINGLES_OFFSET + SINGLES_WIDTH

# A real 3D ball is flown through a Level 1 synthetic scene: hit near the far baseline, one bounce near a
# singles boundary line, then onward. The court frame has Z pointing down so heights are negative Z.
# The ball is drawn into the court render before people and the net so they occlude it naturally.


# One synthetic clip with frames and TrackNet style labels and the exact bounce and camera
@dataclass
class BallScene:
    scene_id: str
    frames: list[np.ndarray]
    labels: pd.DataFrame
    camera: Camera
    bounces: list[dict[str, Any]]
    image_size: tuple[int, int]

    # Exact Level 1 result from the true camera so tests can use the court prior without running Level 1
    def level1_result(self) -> Level1Result:
        H_c2i = self.camera.H_court2img
        return Level1Result(clip_id=self.scene_id, source="manual", status="ok", image_size=self.image_size,
                            H_img2court=invert_homography(H_c2i), H_court2img=H_c2i)


# Picks a bounce point within near_line_m of a near half boundary line
def sample_bounce_point(rng: np.random.Generator, near_m: float) -> np.ndarray:
    side = rng.choice(["baseline", "left", "right"])
    off = rng.uniform(-near_m, near_m)
    if side == "baseline":
        return np.array([rng.uniform(X_SL + 0.3, X_SR - 0.3), COURT_LENGTH + off])
    x = X_SL if side == "left" else X_SR
    return np.array([x + off, rng.uniform(COURT_LENGTH / 2 + 2.0, COURT_LENGTH - 0.5)])


# Ball center positions at times t for a shot from start to a bounce at time tb then a damped rebound
def ball_positions(t: np.ndarray, start: np.ndarray, bounce_xy: np.ndarray, tb: float, e: float, mu: float
                   ) -> np.ndarray:
    v_xy = (bounce_xy - start[:2]) / tb
    vz = (-start[2] - 0.5 * G * tb ** 2) / tb
    vz_b = vz + G * tb
    P = np.empty((len(t), 3))
    pre = t <= tb
    P[pre, :2] = start[:2] + np.outer(t[pre], v_xy)
    P[pre, 2] = start[2] + vz * t[pre] + 0.5 * G * t[pre] ** 2
    s = t[~pre] - tb
    P[~pre, :2] = bounce_xy + np.outer(s, mu * v_xy)
    P[~pre, 2] = -e * vz_b * s + 0.5 * G * s ** 2
    P[:, 2] = np.minimum(P[:, 2], -BALL_RADIUS_M)
    return P


# Draws the motion blurred ball by averaging antialiased disks over the exposure and returns its coverage
def draw_ball(img: np.ndarray, cam: Camera, P_sub: np.ndarray, bgr: np.ndarray) -> np.ndarray:
    uv, depth = cam.project(P_sub)
    cov = np.zeros(img.shape[:2], np.float32)
    S = 16
    for (u, v), z in zip(uv, depth):
        if z <= 0.1:
            continue
        r = cam.f_px * BALL_RADIUS_M / z
        layer = np.zeros_like(cov)
        cv2.circle(layer, (int(round(u * S)), int(round(v * S))), max(1, int(round(r * S))), 1.0, -1,
                   cv2.LINE_AA, 4)
        cov += layer
    cov /= max(1, len(P_sub))
    a = cov[..., None]
    img[:] = np.clip(img * (1 - a) + bgr * a, 0, 255).astype(np.uint8)
    return cov


# Generates one clip from a seed using the Level 1 scene generator plus a ball
def generate_ball_scene(seed: int, cfg: dict[str, Any], l1_cfg: dict[str, Any], scene_id: str | None = None
                        ) -> BallScene:
    s = get(cfg, "synth")
    rng = np.random.default_rng(seed)
    cam = sample_camera(rng, l1_cfg)
    look = sample_look(rng, l1_cfg)
    people = sample_people(rng, l1_cfg)
    base = render_court(cam, look, l1_cfg, rng)
    W, H = get(l1_cfg, "image_size")
    fps, n = float(get(cfg, "fps")), int(s["n_frames"])

    tb = rng.uniform(*s["bounce_time_s"])
    start = np.array([rng.uniform(X_SL + 0.5, X_SR - 0.5), rng.uniform(-1.0, 0.5), -rng.uniform(*s["start_height_m"])])
    bxy = sample_bounce_point(rng, s["near_line_m"])
    t0 = rng.uniform(0.0, 0.15)
    e, mu = s["restitution"], s["bounce_friction"]
    bgr = np.asarray(s["ball_bgr"], np.float32)
    half = 0.5 * s["exposure_frac"] / fps
    sub = np.linspace(-half, half, int(s["blur_subsamples"]))

    frames, rows = [], []
    for k in range(n):
        tk = t0 + k / fps
        pos = [np.asarray(p["pos"]) + np.asarray(p["vel"]) * k / fps for p in people]
        with_ball = base.copy()
        cov = draw_ball(with_ball, cam, ball_positions(tk + sub, start, bxy, tb, e, mu), bgr)
        img = compose_frame(with_ball, cam, look, people, pos)
        clean = compose_frame(base, cam, look, people, pos)
        frames.append(finish(img, look, rng))

        uv, depth = cam.project(ball_positions(np.array([tk]), start, bxy, tb, e, mu))
        u, v = uv[0]
        inside = depth[0] > 0.1 and 0 <= u < W and 0 <= v < H
        ball_px = cov > 0.25
        shown = float(np.mean(np.any(img[ball_px] != clean[ball_px], axis=1))) if ball_px.any() else 0.0
        vis = 0 if not inside else (1 if shown > 0.5 else 3)
        status = 2 if abs(tk - tb) <= 0.5 / fps else 0
        rows.append({"frame": k, "file": f"{k:04d}.jpg", "visibility": vis,
                     "x": u if inside else np.nan, "y": v if inside else np.nan, "status": status})

    bounces = [{"t_frame": float((tb - t0) * fps), "court_xy": bxy.tolist()}] if 0 <= tb - t0 <= (n - 1) / fps else []
    return BallScene(scene_id or f"synthball_{seed}", frames, pd.DataFrame(rows), cam, bounces, (int(W), int(H)))


# Saves a scene in TrackNet layout with Label.csv plus the exact ground truth and Level 1 result
def save_ball_scene(scene: BallScene, root: Path, game: str = "game1", clip: str | None = None) -> Path:
    d = Path(root) / game / (clip or scene.scene_id)
    d.mkdir(parents=True, exist_ok=True)
    lines = ["file name,visibility,x-coordinate,y-coordinate,status"]
    for f, r in zip(scene.frames, scene.labels.itertuples()):
        cv2.imwrite(str(d / r.file), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        xy = ",," if r.visibility == 0 else f",{r.x:.1f},{r.y:.1f}"
        lines.append(f"{r.file},{r.visibility}{xy},{int(r.status)}")
    (d / "Label.csv").write_text("\n".join(lines) + "\n")
    with open(d / "gt.json", "w") as f:
        json.dump({"bounces": scene.bounces, "K": scene.camera.K.tolist(), "R": scene.camera.R.tolist(),
                   "t": scene.camera.t.tolist()}, f, indent=2)
    return d


# One still image of a clip with the true path in red and the tracked path in green or orange where predicted
def trajectory_image(scene: BallScene, track: Any, roi: np.ndarray | None = None) -> np.ndarray:
    k = int(round(scene.bounces[0]["t_frame"])) if scene.bounces else len(scene.frames) // 2
    img = scene.frames[min(k, len(scene.frames) - 1)].copy()
    if roi is not None:
        edges = cv2.morphologyEx(roi, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        img[edges] = (255, 200, 0)
    gt = scene.labels
    for a, b in zip(gt.itertuples(), gt.iloc[1:].itertuples()):
        if np.isfinite([a.x, a.y, b.x, b.y]).all():
            cv2.line(img, (int(a.x), int(a.y)), (int(b.x), int(b.y)), (0, 0, 255), 2, cv2.LINE_AA)
    for st, x, y in track.df[["state", "x", "y"]].itertuples(index=False):
        if st != "none":
            cv2.circle(img, (int(round(x)), int(round(y))), 4,
                       (0, 220, 0) if st == "detected" else (0, 165, 255), -1, cv2.LINE_AA)
    if scene.bounces:
        uv, _ = scene.camera.project(np.array([[*scene.bounces[0]["court_xy"], 0.0]]))
        cv2.drawMarker(img, (int(uv[0, 0]), int(uv[0, 1])), (255, 0, 255), cv2.MARKER_DIAMOND, 18, 2)
    legend = (("true path", (0, 0, 255)), ("tracked: detected", (0, 220, 0)),
              ("tracked: predicted", (0, 165, 255)), ("true bounce", (255, 0, 255)), ("search region", (255, 200, 0)))
    cv2.rectangle(img, (10, 12), (290, 22 + 30 * len(legend)), (20, 20, 20), -1)
    for i, (txt, col) in enumerate(legend):
        cv2.putText(img, txt, (20, 40 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    return img


# Command line that generates synthetic ball clips and scores the tracker with and without the court prior
def main(argv: list[str] | None = None) -> int:
    from .court_prior import prior_from_result
    from .detect import BallDetector, frames_from_list
    from .evaluate import detector_recall, evaluate_track, summarize
    from .tracker import track_candidates
    from .viz import draw_ball, write_video

    ap = argparse.ArgumentParser(description="Evaluate Level 2 on synthetic clips with exact ground truth")
    ap.add_argument("--n", type=int, default=10, help="number of clips")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--save", action="store_true", help="also write the clips in TrackNet layout")
    ap.add_argument("--video", action="store_true", help="write an overlay video and a summary image per clip")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    cfg, l1_cfg = load_config(args.config), load_level1_config()
    out_dir = resolve_path(cfg, "outputs_dir") / "synth"
    tol = float(get(cfg, "eval.tol_px"))
    res: dict[str, list] = {"no prior": [], "court prior": []}
    for i in range(args.n):
        sc = generate_ball_scene(args.seed + i, cfg, l1_cfg)
        if args.save:
            save_ball_scene(sc, out_dir / "clips", "game1", f"Clip{i + 1}")
        line = f"{sc.scene_id}"
        for name, prior in (("no prior", None), ("court prior", prior_from_result(sc.level1_result(), cfg))):
            cands = BallDetector(cfg, prior).detect_clip(frames_from_list(sc.frames))
            track = track_candidates(cands, sc.scene_id, cfg)
            r = evaluate_track(track, sc.labels, tol)
            r["det_recall"] = detector_recall(cands, sc.labels, tol)
            r["mean_candidates"] = float(np.mean([len(c) for c in cands]))
            res[name].append(r)
            line += f"  {name} F1 {r['f1']:.3f}"
            if args.video and prior is not None:
                roi = prior.roi_mask
                gt = sc.labels
                vdir = out_dir / "videos"
                write_video((draw_ball(f, track, i, gt_xy=(gt.x[i], gt.y[i]), roi=roi)
                             for i, f in enumerate(sc.frames)), vdir / f"{sc.scene_id}.mp4", float(get(cfg, "fps")))
                vdir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(vdir / f"{sc.scene_id}_summary.png"), trajectory_image(sc, track, roi))
        print(line)
    print()
    for name, rs in res.items():
        table = summarize(rs)
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / f"metrics_{name.replace(' ', '_')}.csv", index=False)
        a = table.iloc[-1]
        print(f"{name:12s} F1 {a.f1:.3f}  P {a.precision:.3f}  R {a.recall:.3f}  err {a.mean_err_px:.2f} px  "
              f"det_recall {a.det_recall:.3f}  candidates/frame {a.mean_candidates:.1f}  "
              f"occluded recall {a.recall_vis3:.2f}  bounce recall {a.recall_bounce:.2f}")
    if args.video:
        print(f"\nvideos and summary images written to {out_dir / 'videos'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
