from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .detect import Candidate
from .io_schema import STATE_NONE, BallTrack

# Per frame with tolerance tol a true positive has both a prediction and a ball within tol.
# A prediction without a ball or too far away is a false positive and a ball without a close prediction
# is a false negative so a far off prediction on a ball frame counts as both.


# Precision recall and F1 from counts
def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# One row per frame with the ground truth and prediction and their distance
def frame_errors(track: BallTrack, labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.set_index("frame")
    df = track.df
    n = min(len(df), int(lab.index.max()) + 1)
    gt = lab.reindex(range(n))
    has_gt = gt["x"].notna().to_numpy()
    has_pr = (df["state"].iloc[:n] != STATE_NONE).to_numpy()
    dist = np.hypot(df["x"].iloc[:n].to_numpy() - gt["x"].to_numpy(), df["y"].iloc[:n].to_numpy() - gt["y"].to_numpy())
    return pd.DataFrame({"frame": np.arange(n), "has_gt": has_gt, "has_pred": has_pr, "dist": dist,
                         "state": df["state"].iloc[:n].to_numpy(),
                         "visibility": gt["visibility"].fillna(0).astype(int).to_numpy(),
                         "status": gt["status"].to_numpy()})


# Detection and localization and continuity metrics for one clip
def evaluate_track(track: BallTrack, labels: pd.DataFrame, tol_px: float = 5.0) -> dict[str, Any]:
    e = frame_errors(track, labels)
    close = (e["dist"] <= tol_px).to_numpy()
    tp = int(close.sum())
    fp = int((e["has_pred"].to_numpy() & ~close).sum())
    fn = int((e["has_gt"].to_numpy() & ~close).sum())
    p, r, f1 = prf(tp, fp, fn)
    good = e.loc[close, "dist"]
    hp = e["has_pred"].astype(int).to_numpy()
    segments = int(hp[0] + np.sum(np.diff(hp) == 1)) if len(hp) else 0
    res = {"clip_id": track.clip_id, "tol_px": tol_px, "tp": tp, "fp": fp, "fn": fn,
           "precision": p, "recall": r, "f1": f1,
           "mean_err_px": float(good.mean()) if len(good) else np.nan,
           "median_err_px": float(good.median()) if len(good) else np.nan,
           "segments": segments, "interruptions": max(0, segments - 1)}
    for v in (1, 2, 3):
        sel = (e["visibility"] == v).to_numpy()
        res[f"recall_vis{v}"] = float(close[sel].mean()) if sel.any() else np.nan
    sel = (e["status"] == 2).to_numpy() & e["has_gt"].to_numpy()
    res["recall_bounce"] = float(close[sel].mean()) if sel.any() else np.nan
    return res


# Fraction of ball frames where any candidate is within tol which caps what the tracker can reach
def detector_recall(cands: list[list[Candidate]], labels: pd.DataFrame, tol_px: float = 5.0) -> float:
    hit = total = 0
    for f, x, y in labels[["frame", "x", "y"]].itertuples(index=False):
        if np.isnan(x) or f >= len(cands):
            continue
        total += 1
        hit += any(np.hypot(c.x - x, c.y - y) <= tol_px for c in cands[int(f)])
    return hit / total if total else float("nan")


# Per clip table plus a pooled ALL row from summed counts
def summarize(results: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    if df.empty:
        return df
    tp, fp, fn = int(df["tp"].sum()), int(df["fp"].sum()), int(df["fn"].sum())
    p, r, f1 = prf(tp, fp, fn)
    row = {"clip_id": "ALL", "tol_px": df["tol_px"].iloc[0], "tp": tp, "fp": fp, "fn": fn,
           "precision": p, "recall": r, "f1": f1, "mean_err_px": df["mean_err_px"].mean(),
           "median_err_px": df["median_err_px"].median(), "segments": int(df["segments"].sum()),
           "interruptions": int(df["interruptions"].sum())}
    for c in df.columns:
        if c not in row and pd.api.types.is_numeric_dtype(df[c]):
            row[c] = df[c].mean()
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)
