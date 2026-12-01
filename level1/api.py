from __future__ import annotations

from pathlib import Path

import numpy as np

from .court_model import default_model
from .homography import apply_homography
from .io_schema import Level1Result
from .uncertainty import UncertaintyMap


# Parses a Level 1 result file and remembers its folder so the uncertainty map can be found
def load_level1(path: str | Path) -> Level1Result:
    result = Level1Result.load(path)
    result.base_dir = Path(path).parent
    return result


# Maps image pixels to court meters with H_img2court
def image_to_court(pts_uv: np.ndarray, H: np.ndarray) -> np.ndarray:
    return apply_homography(H, np.atleast_2d(pts_uv))


# Maps court meters to image pixels with H_court2img
def court_to_image(pts_xy: np.ndarray, H_inv: np.ndarray) -> np.ndarray:
    return apply_homography(H_inv, np.atleast_2d(pts_xy))


# Returns the 1 sigma court plane error in cm perpendicular to the nearest boundary line at court points
def position_sigma_cm(pts_xy: np.ndarray, result: Level1Result) -> np.ndarray:
    umap = getattr(result, "unc_map", None)
    if umap is None:
        if not result.uncertainty or not result.uncertainty.get("map_file"):
            raise ValueError(f"{result.clip_id} has no uncertainty map")
        umap = UncertaintyMap.load(Path(getattr(result, "base_dir", ".")) / result.uncertainty["map_file"])
        result.unc_map = umap
    return umap.position_sigma(pts_xy)


# Returns the outer edges of the singles sidelines and baselines in meters
def boundary_lines() -> dict:
    return default_model().boundary_lines()
