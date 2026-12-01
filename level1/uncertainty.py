from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .config import get
from .court_model import BOUNDARY_NAMES, CourtModel
from .homography import apply_homography, dlt_homography_batch
from .validate import court_grid


# Monte Carlo court plane error map with per point 1 sigma in cm on a grid and along the boundary lines
@dataclass
class UncertaintyMap:
    sigma_px: float
    xs: np.ndarray
    ys: np.ndarray
    total_cm: np.ndarray
    perp_cm: np.ndarray
    boundary_xy: np.ndarray
    boundary_line: np.ndarray
    boundary_total_cm: np.ndarray
    boundary_perp_cm: np.ndarray
    n_samples: int

    # Per boundary line mean and max of the total sigma and mean of the perpendicular sigma in cm
    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for i, name in enumerate(BOUNDARY_NAMES):
            m = self.boundary_line == i
            out[name] = {"mean": float(self.boundary_total_cm[m].mean()), "max": float(self.boundary_total_cm[m].max()),
                         "perp_mean": float(self.boundary_perp_cm[m].mean())}
        return out

    # Per boundary line max of the perpendicular sigma in cm
    def perp_max(self) -> dict[str, float]:
        return {n: float(self.boundary_perp_cm[self.boundary_line == i].max()) for i, n in enumerate(BOUNDARY_NAMES)}

    # Interpolates the perpendicular or total sigma in cm at court points clamped to the grid
    def position_sigma(self, pts_xy: np.ndarray, component: str = "perp") -> np.ndarray:
        grid = self.perp_cm if component == "perp" else self.total_cm
        p = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))
        q = np.c_[np.clip(p[:, 1], self.ys[0], self.ys[-1]), np.clip(p[:, 0], self.xs[0], self.xs[-1])]
        return RegularGridInterpolator((self.ys, self.xs), grid)(q)

    # Writes the map to an npz file
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, sigma_px=self.sigma_px, xs=self.xs, ys=self.ys, total_cm=self.total_cm,
                            perp_cm=self.perp_cm, boundary_xy=self.boundary_xy, boundary_line=self.boundary_line,
                            boundary_total_cm=self.boundary_total_cm, boundary_perp_cm=self.boundary_perp_cm,
                            boundary_names=np.array(BOUNDARY_NAMES), n_samples=self.n_samples)
        return path

    # Reads a map from an npz file
    @classmethod
    def load(cls, path: str | Path) -> "UncertaintyMap":
        d = np.load(path)
        return cls(float(d["sigma_px"]), d["xs"], d["ys"], d["total_cm"], d["perp_cm"], d["boundary_xy"],
                   d["boundary_line"], d["boundary_total_cm"], d["boundary_perp_cm"], int(d["n_samples"]))


# Court points every spacing along the outer edges of the boundary lines with the line index and inside normal of each
def boundary_samples(spacing_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts, idx, nrm = [], [], []
    for i, (name, b) in enumerate(CourtModel().boundary_lines().items()):
        n = int(np.floor(np.linalg.norm(b["p1"] - b["p0"]) / spacing_m)) + 1
        pts.append(b["p0"] + (b["p1"] - b["p0"]) * np.linspace(0.0, 1.0, n)[:, None])
        idx.append(np.full(n, i))
        nrm.append(np.tile(b["inside_normal"], (n, 1)))
    return np.concatenate(pts), np.concatenate(idx), np.concatenate(nrm)


# Normal of the nearest boundary line at each court point
def nearest_boundary_normal(pts: np.ndarray) -> np.ndarray:
    bl = list(CourtModel().boundary_lines().values())
    d = np.stack([np.abs(np.c_[pts, np.ones(len(pts))] @ (b["line"] / np.linalg.norm(b["line"][:2]))) for b in bl], axis=1)
    normals = np.array([b["inside_normal"] for b in bl])
    return normals[d.argmin(axis=1)]


# Court position errors in meters of every Monte Carlo sample when the fitting keypoints get Gaussian pixel noise
def monte_carlo_errors(H_court2img: np.ndarray, model_xy: np.ndarray, eval_xy: np.ndarray, sigma_px: float,
                       n_samples: int, rng: np.random.Generator) -> np.ndarray:
    model_xy = np.asarray(model_xy, dtype=np.float64)
    uv0 = apply_homography(H_court2img, model_xy)
    img = apply_homography(H_court2img, eval_xy)
    noisy = uv0[None] + rng.normal(0.0, sigma_px, (n_samples,) + uv0.shape)
    Hs = dlt_homography_batch(noisy, np.broadcast_to(model_xy, noisy.shape))
    Hs = Hs[np.isfinite(Hs).all(axis=(1, 2))]
    q = np.einsum("mk,njk->nmj", np.c_[img, np.ones(len(img))], Hs)
    with np.errstate(divide="ignore", invalid="ignore"):
        mapped = q[..., :2] / q[..., 2:3]
    return mapped - eval_xy[None]


# Runs the Monte Carlo for a homography and the keypoints it was fitted from and returns the uncertainty map
def compute_uncertainty(H_court2img: np.ndarray, model_xy: np.ndarray, sigma_px: float, cfg: dict[str, Any],
                        seed: int | None = None) -> UncertaintyMap:
    u = get(cfg, "unc")
    rng = np.random.default_rng(get(cfg, "seeds.monte_carlo") if seed is None else seed)
    bxy, bidx, bnrm = boundary_samples(float(u["spacing_m"]))
    xs, ys = court_grid(float(u["grid_m"]), float(u["margin_m"]))
    gxy = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    gnrm = nearest_boundary_normal(gxy)
    pts = np.r_[bxy, gxy]
    nrm = np.r_[bnrm, gnrm]
    err = monte_carlo_errors(H_court2img, model_xy, pts, float(sigma_px), int(u["n_samples"]), rng)
    ddof = 1 if len(err) > 1 else 0
    total = np.sqrt(err.var(axis=0, ddof=ddof).sum(axis=1)) * 100.0
    perp = np.einsum("nmk,mk->nm", err, nrm).std(axis=0, ddof=ddof) * 100.0
    nb = len(bxy)
    shape = (len(ys), len(xs))
    return UncertaintyMap(float(sigma_px), xs, ys, total[nb:].reshape(shape), perp[nb:].reshape(shape), bxy, bidx,
                          total[:nb], perp[:nb], len(err))


# Keypoint pixel noise for an automatic fit estimated from its residuals corrected for the eight fitted parameters with a floor
def sigma_px_auto(rms_px: float | None, n_points: int, cfg: dict[str, Any]) -> float:
    u = get(cfg, "unc")
    if u["sigma_px_auto"] is not None:
        return float(u["sigma_px_auto"])
    if rms_px is None or n_points <= 4:
        return float(u["sigma_px_fallback"])
    return max(float(u["sigma_px_min"]), float(rms_px) * np.sqrt(2 * n_points / (2 * n_points - 8)))


# Saves a heat map of the perpendicular sigma over the court with the court lines drawn on top
def save_heatmap(umap: UncertaintyMap, path: str | Path, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.2, 7.2), dpi=150)
    dx, dy = umap.xs[1] - umap.xs[0], umap.ys[1] - umap.ys[0]
    ext = (umap.xs[0] - dx / 2, umap.xs[-1] + dx / 2, umap.ys[-1] + dy / 2, umap.ys[0] - dy / 2)
    im = ax.imshow(umap.perp_cm, extent=ext, cmap="Blues", origin="upper", vmin=0.0, interpolation="bilinear")
    for l in CourtModel().lines(on_plane_only=True):
        e = np.array([l.p0, l.p1])
        ax.plot(e[:, 0], e[:, 1], color="#444444", lw=0.8)
    ax.set_xlabel("X m")
    ax.set_ylabel("Y m toward camera")
    ax.set_title(title or f"Perpendicular 1 sigma in cm at {umap.sigma_px:.2f} px", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, label="cm")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
