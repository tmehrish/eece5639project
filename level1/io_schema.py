from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
SOURCES = ("auto", "manual")
STATUSES = ("ok", "auto_failed", "low_confidence")


# Converts a value to a 3x3 float64 matrix and passes None through
def _mat(x: Any, name: str) -> np.ndarray | None:
    if x is None:
        return None
    m = np.asarray(x, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"{name} must be 3x3 but got {m.shape}")
    return m


# One clip's Level 1 output with homographies named by direction
@dataclass
class Level1Result:
    clip_id: str
    source: str
    status: str
    image_size: tuple[int, int]
    H_img2court: np.ndarray
    H_court2img: np.ndarray
    static_check: bool | None = None
    H_img2court_manual: np.ndarray | None = None
    H_img2court_ballplane: np.ndarray | None = None
    keypoints_px: dict[int, tuple[float, float]] = field(default_factory=dict)
    inlier_ids: list[int] = field(default_factory=list)
    validation: dict[str, Any] | None = None
    uncertainty: dict[str, Any] | None = None
    camera: dict[str, Any] | None = None
    config_hash: str | None = None
    git_commit: str | None = None
    schema_version: str = SCHEMA_VERSION

    # Validates source and status and normalizes matrices keypoints and IDs
    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be auto or manual but got {self.source}")
        if self.status not in STATUSES:
            raise ValueError(f"status must be ok or auto_failed or low_confidence but got {self.status}")
        self.H_img2court = _mat(self.H_img2court, "H_img2court")
        self.H_court2img = _mat(self.H_court2img, "H_court2img")
        self.H_img2court_manual = _mat(self.H_img2court_manual, "H_img2court_manual")
        self.H_img2court_ballplane = _mat(self.H_img2court_ballplane, "H_img2court_ballplane")
        self.keypoints_px = {int(k): (float(v[0]), float(v[1])) for k, v in self.keypoints_px.items()}
        self.inlier_ids = [int(i) for i in self.inlier_ids]
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))

    # Converts the result to a JSON ready dict in schema field order
    def to_dict(self) -> dict[str, Any]:
        # Converts an optional matrix to nested lists
        def m(x: np.ndarray | None) -> list | None:
            return None if x is None else x.tolist()

        return {
            "schema_version": self.schema_version,
            "clip_id": self.clip_id,
            "source": self.source,
            "status": self.status,
            "static_check": self.static_check,
            "image_size": list(self.image_size),
            "H_img2court": m(self.H_img2court),
            "H_court2img": m(self.H_court2img),
            "H_img2court_manual": m(self.H_img2court_manual),
            "H_img2court_ballplane": m(self.H_img2court_ballplane),
            "keypoints_px": {str(k): list(v) for k, v in sorted(self.keypoints_px.items())},
            "inlier_ids": self.inlier_ids,
            "validation": self.validation,
            "uncertainty": self.uncertainty,
            "camera": self.camera,
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
        }

    # Builds a result from a parsed dict and rejects other schema versions
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Level1Result":
        if d.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version {d.get('schema_version')}")
        kwargs = {k: d.get(k) for k in cls.__dataclass_fields__ if k in d}
        kwargs["keypoints_px"] = d.get("keypoints_px") or {}
        kwargs["inlier_ids"] = d.get("inlier_ids") or []
        return cls(**kwargs)

    # Writes the result as indented JSON and creates parent folders
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    # Reads a result from a JSON file
    @classmethod
    def load(cls, path: str | Path) -> "Level1Result":
        with open(path) as f:
            return cls.from_dict(json.load(f))
