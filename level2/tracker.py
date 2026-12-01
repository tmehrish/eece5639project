from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import get
from .detect import Candidate
from .io_schema import STATE_DETECTED, STATE_NONE, STATE_PREDICTED, BallTrack
from .kalman import KalmanFilter, make_ball_filter

BIG = 1e9

# Each frame predicts every track then gates candidates by Mahalanobis distance and assigns them with the
# Hungarian method. A match inside the wide gate on a confirmed track is treated as a hit or bounce and the
# covariance is inflated first. Unmatched tracks coast on the prediction and unmatched candidates start
# tentative tracks. After the clip the most ball like confirmed tracks are stitched into one row per frame.


# One track hypothesis with its filter and the per frame rows it produced
@dataclass
class _Track:
    tid: int
    kf: KalmanFilter
    start: int
    confirmed: bool = False
    misses: int = 0
    hits: deque = field(default_factory=deque)
    rows: dict = field(default_factory=dict)

    # Number of frames with a matched detection
    @property
    def n_hits(self) -> int:
        return sum(1 for r in self.rows.values() if r[4] == STATE_DETECTED)

    # Last frame with a matched detection
    def last_hit(self) -> int:
        return max((f for f, r in self.rows.items() if r[4] == STATE_DETECTED), default=self.start)

    # Mean detector score over matched detections
    def mean_score(self) -> float:
        sc = [r[9] for r in self.rows.values() if r[4] == STATE_DETECTED]
        return float(np.mean(sc)) if sc else 0.0

    # Mean per frame displacement between detections which separates the ball from shoes and slow people
    def mean_step_px(self) -> float:
        pts = sorted((f, r[2], r[3]) for f, r in self.rows.items() if r[4] == STATE_DETECTED)
        if len(pts) < 2:
            return 0.0
        a = np.asarray(pts, float)
        return float(np.mean(np.hypot(np.diff(a[:, 1]), np.diff(a[:, 2])) / np.maximum(np.diff(a[:, 0]), 1)))


# Multi hypothesis ball tracker over per frame candidate lists
class BallTracker:
    # Stores the Kalman and tracker settings and the frame interval
    def __init__(self, cfg: dict[str, Any]):
        self.k = get(cfg, "kalman")
        self.t = get(cfg, "tracker")
        self.fps = float(get(cfg, "fps"))
        self.dt = 1.0 / self.fps
        self.reset()

    # Clears all tracks
    def reset(self) -> None:
        self.active: list[_Track] = []
        self.finished: list[_Track] = []
        self._next = 0
        self.frame = -1

    # Saves the filter state for a frame with the matched candidate if there is one
    def _record(self, tr: _Track, f: int, state: str, c: Candidate | None) -> None:
        x, y, vx, vy = tr.kf.x[:4]
        vxx, vyy = tr.kf.pos_var
        raw = (c.x, c.y, c.score) if c is not None else (np.nan, np.nan, np.nan)
        tr.rows[f] = (x, y, raw[0], raw[1], state, vx, vy, vxx, vyy, raw[2])

    # Processes one frame of candidates
    def step(self, cands: list[Candidate]) -> None:
        self.frame += 1
        f, t = self.frame, self.t
        for tr in self.active:
            tr.kf.predict()

        cost = np.full((len(self.active), len(cands)), BIG)
        for i, tr in enumerate(self.active):
            gate = t["wide_gate_chi2"] if tr.confirmed else t["gate_chi2"]
            for j, c in enumerate(cands):
                d2 = tr.kf.mahalanobis2((c.x, c.y))
                if d2 <= gate:
                    cost[i, j] = d2

        used_t, used_c = set(), set()
        if cost.size:
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] >= BIG:
                    continue
                tr, c = self.active[i], cands[j]
                if cost[i, j] > t["gate_chi2"]:
                    tr.kf.inflate(t["q_boost"])
                tr.kf.update((c.x, c.y))
                self._record(tr, f, STATE_DETECTED, c)
                tr.misses = 0
                tr.hits.append(True)
                used_t.add(i)
                used_c.add(j)

        for i, tr in enumerate(self.active):
            if i not in used_t:
                tr.misses += 1
                tr.hits.append(False)
                self._record(tr, f, STATE_PREDICTED, None)
            while len(tr.hits) > t["confirm_window"]:
                tr.hits.popleft()
            if not tr.confirmed and sum(tr.hits) >= t["confirm_hits"]:
                tr.confirmed = True

        keep = []
        for tr in self.active:
            limit = t["max_coast"] if tr.confirmed else 2
            (keep if tr.misses <= limit else self.finished).append(tr)
        self.active = keep

        for j, c in enumerate(cands):
            if j not in used_c:
                tr = _Track(self._next, make_ball_filter((c.x, c.y), self.dt, self.k), f)
                self._next += 1
                tr.hits.append(True)
                self._record(tr, f, STATE_DETECTED, c)
                self.active.append(tr)

    # Runs the tracker over a whole clip
    def run(self, cands_per_frame: list[list[Candidate]]) -> None:
        self.reset()
        for cands in cands_per_frame:
            self.step(cands)
        self.finished += self.active
        self.active = []

    # Stitches the best non overlapping confirmed tracks into a BallTrack and drops coasting after the last hit
    def to_ball_track(self, clip_id: str, n_frames: int, **meta: Any) -> BallTrack:
        out = BallTrack.empty(clip_id, n_frames, self.fps, "tracker", **meta)
        df = out.df
        min_step = float(self.t["min_step_px"])

        # Many hits and ball speed and ball like blobs make a track ball like
        def score(tr: _Track) -> float:
            return tr.n_hits * min(1.0, tr.mean_step_px() / min_step) * tr.mean_score()

        taken = np.zeros(n_frames, bool)
        cols = ["x", "y", "x_raw", "y_raw", "vx", "vy", "var_x", "var_y", "score"]
        for tr in sorted((tr for tr in self.finished if tr.confirmed), key=score, reverse=True):
            if score(tr) <= 0:
                continue
            frames = [fr for fr in sorted(tr.rows) if fr <= tr.last_hit() and fr < n_frames]
            if not frames or taken[frames].any():
                continue
            for fr in frames:
                x, y, xr, yr, st, vx, vy, vxx, vyy, sc = tr.rows[fr]
                df.loc[fr, cols] = [x, y, xr, yr, vx, vy, vxx, vyy, sc]
                df.loc[fr, "state"] = st
                df.loc[fr, "track_id"] = tr.tid
            taken[frames] = True
        out.validate()
        return out


# Runs the tracker on candidates and returns the stitched BallTrack
def track_candidates(cands_per_frame: list[list[Candidate]], clip_id: str, cfg: dict[str, Any],
                     **meta: Any) -> BallTrack:
    tr = BallTracker(cfg)
    tr.run(cands_per_frame)
    return tr.to_ball_track(clip_id, len(cands_per_frame), **meta)
