from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

COURT_LENGTH = 23.77
DOUBLES_WIDTH = 10.97
SINGLES_WIDTH = 8.23
SINGLES_OFFSET = 1.37
NET_Y = COURT_LENGTH / 2
SERVICE_FROM_BASELINE = 5.485
CENTER_X = DOUBLES_WIDTH / 2

X_LD, X_LS, X_C, X_RS, X_RD = 0.0, SINGLES_OFFSET, CENTER_X, DOUBLES_WIDTH - SINGLES_OFFSET, DOUBLES_WIDTH
Y_FB, Y_FS, Y_NS, Y_NB = 0.0, SERVICE_FROM_BASELINE, COURT_LENGTH - SERVICE_FROM_BASELINE, COURT_LENGTH

KEYPOINTS = np.array(
    [
        [X_LD, Y_FB], [X_RD, Y_FB], [X_LD, Y_NB], [X_RD, Y_NB],
        [X_LS, Y_FB], [X_LS, Y_NB], [X_RS, Y_FB], [X_RS, Y_NB],
        [X_LS, Y_FS], [X_RS, Y_FS], [X_LS, Y_NS], [X_RS, Y_NS],
        [X_C, Y_FS], [X_C, Y_NS],
    ],
    dtype=np.float64,
)

KEYPOINT_NAMES = {
    1: "far baseline x left doubles sideline",
    2: "far baseline x right doubles sideline",
    3: "near baseline x left doubles sideline",
    4: "near baseline x right doubles sideline",
    5: "far baseline x left singles sideline",
    6: "near baseline x left singles sideline",
    7: "far baseline x right singles sideline",
    8: "near baseline x right singles sideline",
    9: "far service line x left singles sideline",
    10: "far service line x right singles sideline",
    11: "near service line x left singles sideline",
    12: "near service line x right singles sideline",
    13: "far service line x center service line",
    14: "near service line x center service line",
}

NEAR_KEYPOINTS = (3, 4, 6, 8, 11, 12, 14)
FAR_KEYPOINTS = (1, 2, 5, 7, 9, 10, 13)
CORNER_KEYPOINTS = (1, 2, 3, 4)


# Returns the court coordinates in meters of a keypoint numbered from 1
def keypoint(kp_id: int) -> np.ndarray:
    return KEYPOINTS[kp_id - 1].copy()


# One painted court line whose nominal endpoints are its outer edge with the band extending along inward
@dataclass(frozen=True)
class CourtLine:
    name: str
    family: str
    p0: tuple[float, float]
    p1: tuple[float, float]
    inward: tuple[float, float]
    kind: str
    on_plane: bool = True

    # True for lines painted centered on their nominal coordinate like the center service line and net
    @property
    def centered(self) -> bool:
        return self.inward == (0.0, 0.0)


_LINES: tuple[CourtLine, ...] = (
    CourtLine("far_baseline", "baseline", (X_LD, Y_FB), (X_RD, Y_FB), (0.0, 1.0), "baseline"),
    CourtLine("near_baseline", "baseline", (X_LD, Y_NB), (X_RD, Y_NB), (0.0, -1.0), "baseline"),
    CourtLine("far_service", "baseline", (X_LS, Y_FS), (X_RS, Y_FS), (0.0, 1.0), "other"),
    CourtLine("near_service", "baseline", (X_LS, Y_NS), (X_RS, Y_NS), (0.0, -1.0), "other"),
    CourtLine("left_doubles", "sideline", (X_LD, Y_FB), (X_LD, Y_NB), (1.0, 0.0), "other"),
    CourtLine("right_doubles", "sideline", (X_RD, Y_FB), (X_RD, Y_NB), (-1.0, 0.0), "other"),
    CourtLine("left_singles", "sideline", (X_LS, Y_FB), (X_LS, Y_NB), (1.0, 0.0), "other"),
    CourtLine("right_singles", "sideline", (X_RS, Y_FB), (X_RS, Y_NB), (-1.0, 0.0), "other"),
    CourtLine("center_service", "sideline", (X_C, Y_FS), (X_C, Y_NS), (0.0, 0.0), "other"),
    CourtLine("net", "baseline", (X_LD, NET_Y), (X_RD, NET_Y), (0.0, 0.0), "other", on_plane=False),
)

KEYPOINT_LINES = {
    1: ("far_baseline", "left_doubles"), 2: ("far_baseline", "right_doubles"),
    3: ("near_baseline", "left_doubles"), 4: ("near_baseline", "right_doubles"),
    5: ("far_baseline", "left_singles"), 6: ("near_baseline", "left_singles"),
    7: ("far_baseline", "right_singles"), 8: ("near_baseline", "right_singles"),
    9: ("far_service", "left_singles"), 10: ("far_service", "right_singles"),
    11: ("near_service", "left_singles"), 12: ("near_service", "right_singles"),
    13: ("far_service", "center_service"), 14: ("near_service", "center_service"),
}

MATCH_BASELINE_FAMILY = ("far_baseline", "far_service", "near_service", "near_baseline")
MATCH_SIDELINE_FAMILY = ("left_doubles", "left_singles", "center_service", "right_singles", "right_doubles")
BOUNDARY_NAMES = ("far_baseline", "near_baseline", "left_singles", "right_singles")


# Returns the homogeneous line through two points scaled so a^2 + b^2 = 1
def homogeneous_line(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    l = np.cross(np.append(p0, 1.0), np.append(p1, 1.0))
    return l / np.hypot(l[0], l[1])


# Metric court model with configurable line widths
class CourtModel:
    # Stores the baseline and other line widths in meters
    def __init__(self, baseline_width: float = 0.05, other_width: float = 0.05):
        if baseline_width <= 0 or other_width <= 0:
            raise ValueError("line widths must be positive")
        self.baseline_width = float(baseline_width)
        self.other_width = float(other_width)
        self._by_name = {l.name: l for l in _LINES}

    # Builds the model from the line_width section of the config
    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "CourtModel":
        lw = cfg.get("line_width", {})
        return cls(lw.get("baseline", 0.05), lw.get("other", 0.05))

    # Returns a copy of the 14 keypoints in TennisCourtDetector order
    @property
    def keypoints(self) -> np.ndarray:
        return KEYPOINTS.copy()

    # Returns all court lines or only those on the court plane which excludes the net
    def lines(self, on_plane_only: bool = False) -> list[CourtLine]:
        return [l for l in _LINES if l.on_plane or not on_plane_only]

    # Returns the line with the given name
    def line(self, name: str) -> CourtLine:
        return self._by_name[name]

    # Returns the painted width in meters of a line
    def width(self, line: CourtLine | str) -> float:
        line = self.line(line) if isinstance(line, str) else line
        return self.baseline_width if line.kind == "baseline" else self.other_width

    # Returns the outer edge endpoints of a line which are its nominal ITF coordinates
    def outer_edge(self, name: str) -> np.ndarray:
        l = self.line(name)
        return np.array([l.p0, l.p1], dtype=np.float64)

    # Returns the centerline endpoints which are the outer edge shifted inward by half the width
    def centerline(self, name: str) -> np.ndarray:
        l = self.line(name)
        shift = 0.5 * self.width(l) * np.asarray(l.inward)
        return self.outer_edge(name) + shift

    # Returns the four corners of a line's painted band in meters
    def band_polygon(self, name: str) -> np.ndarray:
        l = self.line(name)
        w = self.width(l)
        p = self.outer_edge(name)
        d = p[1] - p[0]
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        if l.centered:
            a, b = -0.5 * w * n, 0.5 * w * n
        else:
            a, b = np.zeros(2), w * np.asarray(l.inward)
        return np.array([p[0] + a, p[1] + a, p[1] + b, p[0] + b])

    # Returns the 14 keypoints at the intersections of line centerlines which is where they look painted
    def centerline_keypoints(self) -> np.ndarray:
        out = np.empty((14, 2))
        for k, (bl, sl) in KEYPOINT_LINES.items():
            out[k - 1] = [self.centerline(sl)[0, 0], self.centerline(bl)[0, 1]]
        return out

    # Returns outer edges of the singles sidelines and baselines with line coefficients and inside normals
    def boundary_lines(self) -> dict[str, dict[str, Any]]:
        out = {}
        for name in BOUNDARY_NAMES:
            l = self.line(name)
            p = self.outer_edge(name)
            out[name] = {
                "p0": p[0],
                "p1": p[1],
                "line": homogeneous_line(p[0], p[1]),
                "inside_normal": np.asarray(l.inward, dtype=np.float64),
            }
        return out

    # Returns the 3x3 matrix mapping court meters to model_mask pixel coordinates
    def mask_transform(self, scale_px_per_m: float, margin_m: float = 0.0) -> np.ndarray:
        s, o = float(scale_px_per_m), float(margin_m) * float(scale_px_per_m)
        return np.array([[s, 0.0, o], [0.0, s, o], [0.0, 0.0, 1.0]])

    # Renders the line bands into a uint8 mask where a pixel is on when its center lies inside a band
    def model_mask(
        self, scale_px_per_m: float, margin_m: float = 0.0, include_net: bool = False
    ) -> np.ndarray:
        s = float(scale_px_per_m)
        w_px = int(np.ceil((DOUBLES_WIDTH + 2 * margin_m) * s)) + 1
        h_px = int(np.ceil((COURT_LENGTH + 2 * margin_m) * s)) + 1
        T = self.mask_transform(s, margin_m)
        mask = np.zeros((h_px, w_px), np.uint8)

        # Returns the pixel indices i with a <= i < b or the nearest single pixel for bands under 1 px
        def span(a: float, b: float, n: int) -> slice:
            lo, hi = int(np.ceil(a)), int(np.ceil(b))
            if hi <= lo:
                lo = int(np.floor((a + b) / 2 + 0.5))
                hi = lo + 1
            return slice(max(lo, 0), min(hi, n))

        for l in self.lines(on_plane_only=not include_net):
            pix = (np.c_[self.band_polygon(l.name), np.ones(4)] @ T.T)[:, :2]
            (u0, v0), (u1, v1) = pix.min(axis=0), pix.max(axis=0)
            mask[span(v0, v1, h_px), span(u0, u1, w_px)] = 255
        return mask


# Returns a court model with the default 5 cm line widths
def default_model() -> CourtModel:
    return CourtModel()


# Renders the default court model into a mask
def model_mask(scale_px_per_m: float, margin_m: float = 0.0) -> np.ndarray:
    return default_model().model_mask(scale_px_per_m, margin_m)
