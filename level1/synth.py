from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .background import median_background
from .config import get, load_config, resolve_path
from .court_model import CENTER_X, COURT_LENGTH, DOUBLES_WIDTH, KEYPOINTS, NET_Y, CourtModel
from .homography import apply_homography, dlt_homography, invert_homography
from .model_fit import fit_model
from .run import run_front_end

NET_POST_X = (-0.914, DOUBLES_WIDTH + 0.914)
NET_HEIGHT_POST = 1.07
NET_HEIGHT_CENTER = 0.914
NET_TAPE_M = 0.06
SURROUND_SIDE_M = 3.7
SURROUND_END_M = 6.4


# Pinhole camera in the court frame where Z points down so heights above the court are negative Z
@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    # Camera center in court coordinates
    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    # Camera height above the court in meters
    @property
    def height_m(self) -> float:
        return float(-self.center[2])

    # Angle of the optical axis below the horizontal in degrees
    @property
    def pitch_deg(self) -> float:
        return float(np.degrees(np.arcsin(np.clip(self.R[2, 2], -1.0, 1.0))))

    # Focal length in pixels
    @property
    def f_px(self) -> float:
        return float(self.K[0, 0])

    # Homography from court plane meters to image pixels
    @property
    def H_court2img(self) -> np.ndarray:
        G = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.t])
        return G / G[2, 2]

    # Projects N by 3 court points to pixels and also returns their depths in front of the camera
    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Pc = (self.R @ np.asarray(P, dtype=np.float64).T).T + self.t
        uvw = (self.K @ Pc.T).T
        return uvw[:, :2] / uvw[:, 2:3], Pc[:, 2]


# Synthetic scene with its frames and a clean reference and the exact ground truth
@dataclass
class SynthScene:
    scene_id: str
    frames: list[np.ndarray]
    reference: np.ndarray
    camera: Camera
    look: dict[str, Any]
    gt: dict[str, Any]


# Builds the world to camera rotation for a camera at C looking at a target with a small roll
def look_at(C: np.ndarray, target: np.ndarray, roll_deg: float) -> np.ndarray:
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, -1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    a = np.radians(roll_deg)
    r = np.cos(a) * right + np.sin(a) * down
    d = -np.sin(a) * right + np.cos(a) * down
    return np.stack([r, d, fwd])


# Samples a random broadcast camera behind the near baseline that keeps the whole court in the image
def sample_camera(rng: np.random.Generator, cfg: dict[str, Any]) -> Camera:
    W, H = get(cfg, "image_size")
    s = get(cfg, "synth")
    m = s["margin_px"]
    corners = np.c_[KEYPOINTS[:4], np.zeros(4)]
    for _ in range(5000):
        h = rng.uniform(*s["cam_height_m"])
        C = np.array([CENTER_X + rng.uniform(*s["cam_lateral_m"]), COURT_LENGTH + rng.uniform(*s["cam_behind_m"]), -h])
        target = np.array([CENTER_X + rng.uniform(-0.3, 0.3), rng.uniform(*s["target_y_m"]), 0.0])
        R = look_at(C, target, rng.uniform(*s["roll_deg"]))
        pitch = np.degrees(np.arcsin(R[2, 2]))
        if not s["pitch_deg"][0] <= pitch <= s["pitch_deg"][1]:
            continue
        Pc = (R @ (corners - C).T).T
        if np.any(Pc[:, 2] <= 0.5):
            continue
        xn = Pc[:, :2] / Pc[:, 2:3]
        f = rng.uniform(*s["near_width_frac"]) * W / (xn[3, 0] - xn[2, 0])
        uv = f * xn + np.array([W / 2, H / 2])
        if np.all((uv[:, 0] >= m) & (uv[:, 0] <= W - m) & (uv[:, 1] >= m) & (uv[:, 1] <= H - m)):
            K = np.array([[f, 0.0, W / 2], [0.0, f, H / 2], [0.0, 0.0, 1.0]])
            return Camera(K, R, -R @ C)
    raise RuntimeError("could not sample a camera that keeps the court in view")


# Samples surface colors and lighting and image degradation settings for one scene
def sample_look(rng: np.random.Generator, cfg: dict[str, Any]) -> dict[str, Any]:
    s = get(cfg, "synth")
    W, H = get(cfg, "image_size")
    name = str(rng.choice(sorted(s["surfaces"])))
    surf = s["surfaces"][name]
    gain = rng.uniform(*s["brightness_gain"])

    # Adds per channel color jitter and the scene brightness gain to a BGR color
    def jitter(c: list[float]) -> list[float]:
        return np.clip((np.asarray(c, float) + rng.normal(0, s["color_jitter"], 3)) * gain, 0, 255).tolist()

    shadow = None
    if rng.uniform() < s["shadow_prob"]:
        x0, y0 = rng.uniform(0, DOUBLES_WIDTH), rng.uniform(0, COURT_LENGTH)
        a = rng.uniform(0, np.pi)
        shadow = {"line": [float(np.cos(a)), float(np.sin(a)), float(-(np.cos(a) * x0 + np.sin(a) * y0))],
                  "factor": float(rng.uniform(0.55, 0.8))}
    line = float(min(255.0, rng.uniform(*s["line_level"]) * gain))
    court = jitter(surf["court"])
    surround = court if surf["surround"] == surf["court"] else jitter(surf["surround"])
    stands = rng.uniform(30, 90) + rng.normal(0, 10, 3)
    return {
        "surface": name,
        "court_bgr": court,
        "surround_bgr": surround,
        "stands_bgr": np.clip(stands, 0, 255).tolist(),
        "line_bgr": np.clip(line + rng.normal(0, 4, 3), 0, 255).tolist(),
        "stripes": float(surf.get("stripes", 0.0)),
        "shadow": shadow,
        "blur_sigma": float(rng.uniform(*s["blur_sigma"])),
        "sharpen_amount": float(rng.uniform(*s["sharpen_amount"])),
        "sharpen_sigma": float(rng.uniform(*s["sharpen_sigma"])),
        "noise_sigma": float(rng.uniform(*s["noise_sigma"])),
        "jpeg_quality": int(rng.integers(s["jpeg_quality"][0], s["jpeg_quality"][1] + 1)),
        "scoreboard": bool(rng.uniform() < s["scoreboard_prob"]),
        "scoreboard_xy": [int(rng.integers(20, 200)), int(H - rng.integers(70, 120))],
    }


# Samples one player near each baseline plus extra people beside the court with colors and velocities
def sample_people(rng: np.random.Generator, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    s = get(cfg, "synth")
    n = int(rng.integers(s["n_people"][0], s["n_people"][1] + 1))
    speed = s["player_speed_mps"]
    people = []
    for i in range(n):
        if i == 0:
            pos = [rng.uniform(1.0, 10.0), rng.uniform(23.0, 26.0)]
        elif i == 1:
            pos = [rng.uniform(1.0, 10.0), rng.uniform(-2.5, 1.0)]
        else:
            side = rng.choice([-1, 1])
            x = rng.uniform(-3.2, -1.5) if side < 0 else rng.uniform(DOUBLES_WIDTH + 1.5, DOUBLES_WIDTH + 3.2)
            pos = [x, rng.uniform(-3.0, COURT_LENGTH + 3.0)]
        moving = i < 2
        vel = [rng.uniform(-speed, speed), rng.uniform(-speed / 3, speed / 3)] if moving else [0.0, 0.0]
        if rng.uniform() < s["white_clothes_prob"]:
            color = [float(rng.uniform(225, 250))] * 3
        else:
            color = rng.uniform(20, 230, 3).tolist()
        people.append({"pos": pos, "vel": vel, "color": color,
                       "height_m": float(rng.uniform(1.6, 2.0)), "width_m": float(rng.uniform(0.5, 0.7))})
    return people


# Renders the court surface and painted lines and surround and stands with supersampling into a uint8 image
def render_court(cam: Camera, look: dict[str, Any], cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    W, H = get(cfg, "image_size")
    ss = int(get(cfg, "synth.supersample"))
    xs = (np.arange(W * ss) + 0.5) / ss - 0.5
    ys = (np.arange(H * ss) + 0.5) / ss - 0.5
    u, v = np.meshgrid(xs, ys)
    Hi = invert_homography(cam.H_court2img)
    w = Hi[2, 0] * u + Hi[2, 1] * v + Hi[2, 2]
    uc, vc = apply_homography(cam.H_court2img, np.array([[CENTER_X, NET_Y]]))[0]
    w_ref = Hi[2, 0] * uc + Hi[2, 1] * vc + Hi[2, 2]
    ground = (np.sign(w) == np.sign(w_ref)) & (np.abs(w) > 1e-12)
    w = np.where(ground, w, 1.0)
    X = np.where(ground, (Hi[0, 0] * u + Hi[0, 1] * v + Hi[0, 2]) / w, 0.0)
    Y = np.where(ground, (Hi[1, 0] * u + Hi[1, 1] * v + Hi[1, 2]) / w, 0.0)
    del u, v, w

    in_surround = ground & (X >= -SURROUND_SIDE_M) & (X < DOUBLES_WIDTH + SURROUND_SIDE_M) \
        & (Y >= -SURROUND_END_M) & (Y < COURT_LENGTH + SURROUND_END_M)
    in_court = in_surround & (X >= 0) & (X < DOUBLES_WIDTH) & (Y >= 0) & (Y < COURT_LENGTH)

    tex = cv2.GaussianBlur(rng.normal(0, 1, (96, 96)).astype(np.float32), (0, 0), 2.0)
    tex /= tex.std() + 1e-6
    mx = ((X + SURROUND_SIDE_M) * 2.0).astype(np.float32)
    my = ((Y + SURROUND_END_M) * 2.0).astype(np.float32)
    shade = 1.0 + 0.03 * cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if look["stripes"] > 0:
        shade *= 1.0 + look["stripes"] * np.sign(np.sin(np.pi * Y / 1.2))
    if look["shadow"] is not None:
        a, b, c = look["shadow"]["line"]
        shade = np.where(ground & (a * X + b * Y + c > 0), shade * look["shadow"]["factor"], shade)
    del X, Y, mx, my

    crowd = np.asarray(look["stands_bgr"], np.float32) + rng.normal(0, 22, (H // 5 + 1, W // 5 + 1, 1)) \
        + rng.normal(0, 8, (H // 5 + 1, W // 5 + 1, 3))
    crowd = np.clip(crowd, 0, 255).astype(np.float32)
    img = cv2.resize(crowd, (W * ss, H * ss), interpolation=cv2.INTER_NEAREST)
    for mask, key in ((in_surround, "surround_bgr"), (in_court, "court_bgr")):
        img[mask] = np.asarray(look[key], np.float32)
    img[in_surround] *= shade[in_surround][:, None].astype(np.float32)
    img = img.reshape(H, ss, W, ss, 3).mean(axis=(1, 3))
    shade_px = np.where(in_surround, shade, 1.0).reshape(H, ss, W, ss).mean(axis=(1, 3))
    cov = line_coverage(Hi, CourtModel.from_config(cfg), W, H, int(get(cfg, "synth.line_subsamples")))[..., None]
    line = np.asarray(look["line_bgr"], np.float32) * shade_px[..., None]
    img = img * (1.0 - cov) + line * cov
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# Fraction of each pixel covered by painted line bands using dense subsamples only in strips around the lines
def line_coverage(H_img2court: np.ndarray, model: CourtModel, W: int, H: int, n_sub: int) -> np.ndarray:
    H_c2i = invert_homography(H_img2court)
    near = np.zeros((H, W), np.uint8)
    bands = []
    for l in model.lines(on_plane_only=True):
        poly = model.band_polygon(l.name)
        bands.append((poly.min(axis=0), poly.max(axis=0)))
        pix = apply_homography(H_c2i, poly)
        cv2.fillConvexPoly(near, np.round(pix * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    near = cv2.dilate(near, np.ones((5, 5), np.uint8))
    vs, us = np.nonzero(near)
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    ou, ov = [a.ravel() for a in np.meshgrid(off, off)]
    cov = np.zeros((H, W), np.float32)
    chunk = max(1, 4_000_000 // (n_sub * n_sub))
    for s in range(0, len(us), chunk):
        u = us[s:s + chunk, None] + ou[None, :]
        v = vs[s:s + chunk, None] + ov[None, :]
        w = H_img2court[2, 0] * u + H_img2court[2, 1] * v + H_img2court[2, 2]
        X = (H_img2court[0, 0] * u + H_img2court[0, 1] * v + H_img2court[0, 2]) / w
        Y = (H_img2court[1, 0] * u + H_img2court[1, 1] * v + H_img2court[1, 2]) / w
        inside = np.zeros(X.shape, bool)
        for (x0, y0), (x1, y1) in bands:
            inside |= (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
        cov[vs[s:s + chunk], us[s:s + chunk]] = inside.mean(axis=1)
    return cov


# Draws one person as a filled ellipse body with a head standing at a court position
def draw_person(img: np.ndarray, cam: Camera, person: dict[str, Any], pos: np.ndarray) -> None:
    h, wd = person["height_m"], person["width_m"]
    pts = np.array([[pos[0], pos[1], 0.0], [pos[0], pos[1], -0.8 * h], [pos[0], pos[1], -0.92 * h]])
    uv, depth = cam.project(pts)
    if np.any(depth <= 0.1):
        return
    foot, top, head = uv
    half_h = np.linalg.norm(top - foot) / 2
    half_w = half_h * wd / (0.8 * h)
    ang = np.degrees(np.arctan2(top[1] - foot[1], top[0] - foot[0])) + 90.0
    S = 16
    c = tuple(np.round((foot + top) / 2 * S).astype(int))
    cv2.ellipse(img, c, (int(half_w * S), int(half_h * S)), ang, 0, 360, person["color"], -1, cv2.LINE_AA, 4)
    cv2.circle(img, tuple(np.round(head * S).astype(int)), int(half_w * 0.6 * S), (110, 150, 200), -1, cv2.LINE_AA, 4)


# Draws the net mesh and tape and posts which stand above the court plane
def draw_net(img: np.ndarray, cam: Camera) -> np.ndarray:
    xs = np.linspace(NET_POST_X[0], NET_POST_X[1], 41)
    hgt = NET_HEIGHT_CENTER + (NET_HEIGHT_POST - NET_HEIGHT_CENTER) * np.abs(xs - CENTER_X) / (NET_POST_X[1] - CENTER_X)
    ys = np.full_like(xs, NET_Y)
    ground, d0 = cam.project(np.c_[xs, ys, np.zeros_like(xs)])
    top, d1 = cam.project(np.c_[xs, ys, -hgt])
    tape_low, d2 = cam.project(np.c_[xs, ys, -(hgt - NET_TAPE_M)])
    if min(d0.min(), d1.min(), d2.min()) <= 0.1:
        return img
    S = 16
    mesh = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mesh, [np.round(np.vstack([ground, tape_low[::-1]]) * S).astype(np.int32)], 255, cv2.LINE_AA, 4)
    alpha = (mesh.astype(np.float32) / 255.0 * 0.35)[..., None]
    out = (img.astype(np.float32) * (1 - alpha) + 25.0 * alpha).astype(np.uint8)
    cv2.fillPoly(out, [np.round(np.vstack([top, tape_low[::-1]]) * S).astype(np.int32)], (235, 235, 235), cv2.LINE_AA, 4)
    for i in (0, -1):
        cv2.line(out, tuple(np.round(ground[i] * S).astype(int)), tuple(np.round(top[i] * S).astype(int)),
                 (40, 40, 40), 4, cv2.LINE_AA, 4)
    return out


# Draws a broadcast style score box with text
def draw_scoreboard(img: np.ndarray, look: dict[str, Any]) -> None:
    x, y = look["scoreboard_xy"]
    cv2.rectangle(img, (x, y), (x + 230, y + 52), (25, 25, 25), -1)
    cv2.putText(img, "PLAYER A   6  4", (x + 10, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(img, "PLAYER B   3  2", (x + 10, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 1, cv2.LINE_AA)


# Builds one frame from the static court render with people and the net drawn from far to near
def compose_frame(base: np.ndarray, cam: Camera, look: dict[str, Any], people: list[dict[str, Any]],
                  positions: list[np.ndarray]) -> np.ndarray:
    img = base.copy()
    order = sorted(range(len(people)), key=lambda i: positions[i][1])
    for i in order:
        if positions[i][1] < NET_Y:
            draw_person(img, cam, people[i], positions[i])
    img = draw_net(img, cam)
    for i in order:
        if positions[i][1] >= NET_Y:
            draw_person(img, cam, people[i], positions[i])
    if look["scoreboard"]:
        draw_scoreboard(img, look)
    return img


# Applies blur and broadcast sharpening and optionally sensor noise and JPEG compression and returns a uint8 frame
def finish(img: np.ndarray, look: dict[str, Any], rng: np.random.Generator, degrade: bool = True) -> np.ndarray:
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), look["blur_sigma"])
    f = f + look["sharpen_amount"] * (f - cv2.GaussianBlur(f, (0, 0), look["sharpen_sigma"]))
    if not degrade:
        return np.clip(np.round(f), 0, 255).astype(np.uint8)
    f += rng.normal(0, look["noise_sigma"], f.shape).astype(np.float32)
    out = np.clip(np.round(f), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, look["jpeg_quality"]])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# Collects the exact camera and homography and keypoints of a scene into a JSON ready dict
def ground_truth(scene_id: str, seed: int, cam: Camera, look: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    H_c2i = cam.H_court2img
    kps = apply_homography(H_c2i, KEYPOINTS)
    return {
        "scene_id": scene_id,
        "seed": int(seed),
        "world_frame": "court frame in meters with Z pointing down into the court",
        "image_size": list(get(cfg, "image_size")),
        "K": cam.K.tolist(),
        "R": cam.R.tolist(),
        "t": cam.t.tolist(),
        "camera_center_m": cam.center.tolist(),
        "camera_height_m": cam.height_m,
        "pitch_deg": cam.pitch_deg,
        "f_px": cam.f_px,
        "H_court2img": H_c2i.tolist(),
        "H_img2court": invert_homography(H_c2i).tolist(),
        "keypoints_px": {str(i + 1): kps[i].tolist() for i in range(14)},
        "look": look,
    }


# Generates one scene from a seed with n_frames frames that share one camera and moving players
def generate_scene(seed: int, cfg: dict[str, Any], n_frames: int = 1, scene_id: str | None = None) -> SynthScene:
    rng = np.random.default_rng(seed)
    scene_id = scene_id or f"synth_{seed}"
    cam = sample_camera(rng, cfg)
    look = sample_look(rng, cfg)
    people = sample_people(rng, cfg)
    base = render_court(cam, look, cfg, rng)
    fps = float(get(cfg, "synth.fps"))
    frames = []
    for k in range(n_frames):
        pos = [np.asarray(p["pos"]) + np.asarray(p["vel"]) * k / fps for p in people]
        frames.append(finish(compose_frame(base, cam, look, people, pos), look, rng))
    reference = finish(compose_frame(base, cam, look, [], []), look, rng, degrade=False)
    return SynthScene(scene_id, frames, reference, cam, look, ground_truth(scene_id, seed, cam, look, cfg))


# Saves the frames in TrackNet folder layout with the clean reference and ground truth JSON
def save_scene(scene: SynthScene, out_dir: Path) -> Path:
    d = out_dir / scene.scene_id
    d.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(scene.frames):
        cv2.imwrite(str(d / f"{i:04d}.png"), fr)
    cv2.imwrite(str(d / "reference.png"), scene.reference)
    with open(d / "gt.json", "w") as f:
        json.dump(scene.gt, f, indent=2)
    return d


# Court plane error in cm along the singles boundary lines when an estimated homography replaces the true one
def boundary_error_cm(H_est_img2court: np.ndarray, H_true_court2img: np.ndarray, spacing_m: float = 0.25) -> dict[str, Any]:
    out: dict[str, Any] = {}
    tot_all, perp_all = [], []
    for name, b in CourtModel().boundary_lines().items():
        p0, p1 = b["p0"], b["p1"]
        n = int(np.floor(np.linalg.norm(p1 - p0) / spacing_m)) + 1
        pts = p0 + (p1 - p0) * np.linspace(0.0, 1.0, n)[:, None]
        err = apply_homography(H_est_img2court, apply_homography(H_true_court2img, pts)) - pts
        tot = np.linalg.norm(err, axis=1) * 100.0
        perp = np.abs(err @ b["inside_normal"]) * 100.0
        out[name] = {"mean": float(tot.mean()), "max": float(tot.max()), "perp_mean": float(perp.mean())}
        tot_all.append(tot)
        perp_all.append(perp)
    tot_all, perp_all = np.concatenate(tot_all), np.concatenate(perp_all)
    out["mean"], out["max"], out["perp_mean"] = float(tot_all.mean()), float(tot_all.max()), float(perp_all.mean())
    return out


# Pixel distance between keypoints projected by an estimated homography and the true keypoints
def keypoint_error_px(H_est_court2img: np.ndarray, gt: dict[str, Any]) -> np.ndarray:
    true = np.array([gt["keypoints_px"][str(i)] for i in range(1, 15)])
    return np.linalg.norm(apply_homography(H_est_court2img, KEYPOINTS) - true, axis=1)


# Runs an estimator that returns H_img2court or None on scenes and returns per scene errors
def evaluate_estimator(estimator: Callable[[SynthScene], np.ndarray | None], scenes: list[SynthScene],
                       cfg: dict[str, Any]) -> list[dict[str, Any]]:
    spacing = float(get(cfg, "synth.eval_spacing_m"))
    rows = []
    for scene in scenes:
        H_est = estimator(scene)
        row: dict[str, Any] = {"scene_id": scene.scene_id, "surface": scene.look["surface"], "ok": H_est is not None}
        if H_est is not None:
            H_true = np.asarray(scene.gt["H_court2img"])
            row["boundary"] = boundary_error_cm(H_est, H_true, spacing)
            row["keypoint_px"] = keypoint_error_px(invert_homography(H_est), scene.gt).tolist()
        rows.append(row)
    return rows


# Returns an estimator that fits H by DLT to the true keypoints plus Gaussian pixel noise
def oracle_estimator(sigma_px: float, ids: tuple[int, ...], seed: int) -> Callable[[SynthScene], np.ndarray]:
    rng = np.random.default_rng(seed)

    # Fits H to the noisy true keypoints of one scene
    def est(scene: SynthScene) -> np.ndarray:
        uv = np.array([scene.gt["keypoints_px"][str(i)] for i in ids])
        uv = uv + rng.normal(0, sigma_px, uv.shape)
        return dlt_homography(uv, KEYPOINTS[np.array(ids) - 1])

    return est


# Returns an estimator that runs the automatic pipeline on a scene using the median background for clips
def pipeline_estimator(cfg: dict[str, Any]) -> Callable[[SynthScene], np.ndarray | None]:
    # Runs the front end and model fit on one scene and returns H_img2court or None when the fit fails
    def est(scene: SynthScene) -> np.ndarray | None:
        img = scene.frames[0] if len(scene.frames) == 1 else median_background(scene.frames, 1e9)[0]
        fe = run_front_end(img, cfg)
        fr = fit_model(fe.lines, fe.keypoints, fe.mask.mask, cfg)
        return None if fr.status == "auto_failed" else fr.H_img2court

    return est


# Tiles the first frames of several scenes into one preview image
def contact_sheet(frames: list[np.ndarray], cols: int = 4, width: int = 480) -> np.ndarray:
    tiles = [cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1]))) for f in frames]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


# Command line that generates scenes and saves them and reports how keypoint noise turns into boundary error
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic court scenes with exact ground truth")
    ap.add_argument("--n", type=int, default=200, help="number of scenes")
    ap.add_argument("--frames", type=int, default=1, help="frames per scene with moving players")
    ap.add_argument("--seed", type=int, default=None, help="base seed which defaults to the config value")
    ap.add_argument("--out", type=Path, default=None, help="output folder which defaults to paths synth_dir")
    ap.add_argument("--oracle-sigma", type=float, nargs="*", default=[0.0, 0.5, 1.0, 2.0],
                    help="keypoint noise levels in px for the DLT sanity check")
    ap.add_argument("--no-save", action="store_true", help="do not write scenes to disk")
    ap.add_argument("--evaluate", action="store_true", help="run the automatic pipeline on every scene and report errors")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    base_seed = int(get(cfg, "seeds.synth") if args.seed is None else args.seed)
    seeds = [base_seed * 100_000 + i for i in range(args.n)]
    out_dir = args.out or resolve_path(cfg, "synth_dir")

    t0 = time.time()
    previews = []
    kept: list[SynthScene] = []
    surfaces: dict[str, int] = {}
    evals: list[dict[str, Any]] = []
    est = pipeline_estimator(cfg) if args.evaluate else None
    for seed in seeds:
        scene = generate_scene(seed, cfg, args.frames)
        if est is not None:
            evals += evaluate_estimator(est, [scene], cfg)
        surfaces[scene.look["surface"]] = surfaces.get(scene.look["surface"], 0) + 1
        if len(previews) < 12:
            previews.append(scene.frames[0])
        if len(kept) < 50:
            kept.append(SynthScene(scene.scene_id, [], scene.reference, scene.camera, scene.look, scene.gt))
        if not args.no_save:
            save_scene(scene, out_dir)
    dt = time.time() - t0
    print(f"generated {args.n} scenes in {dt:.0f} s  surfaces {surfaces}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "preview.png"), contact_sheet(previews))
    print(f"preview written to {out_dir / 'preview.png'}")

    if evals:
        ok = [r for r in evals if r["ok"]]
        means = np.array([r["boundary"]["mean"] for r in ok])
        print(f"pipeline accepted {len(ok)} of {len(evals)} scenes")
        if len(means):
            print(f"boundary error cm  mean {means.mean():.2f}  median {np.median(means):.2f}  "
                  f"under 1 cm {np.mean(means < 1) * 100:.0f}%  under 5 cm {np.mean(means < 5) * 100:.0f}%  max {means.max():.1f}")
            by_surface: dict[str, list[float]] = {}
            for r in ok:
                by_surface.setdefault(r["surface"], []).append(r["boundary"]["mean"])
            print("  by surface " + "  ".join(f"{k} {np.median(v):.2f}" for k, v in sorted(by_surface.items())))
        with open(out_dir / "evaluation.json", "w") as f:
            json.dump(evals, f, indent=1)
    if args.oracle_sigma:
        print(f"DLT from noisy true keypoints on {len(kept)} scenes  boundary error in cm")
        print(f"{'sigma px':>9} {'4 corners mean':>15} {'4 corners max':>14} {'14 points mean':>15} {'14 points max':>14}")
        for sigma in args.oracle_sigma:
            cells = []
            for ids in ((1, 2, 3, 4), tuple(range(1, 15))):
                rows = evaluate_estimator(oracle_estimator(sigma, ids, base_seed), kept, cfg)
                cells += [np.mean([r["boundary"]["mean"] for r in rows]), np.max([r["boundary"]["max"] for r in rows])]
            print(f"{sigma:9.2f} {cells[0]:15.2f} {cells[1]:14.2f} {cells[2]:15.2f} {cells[3]:14.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
