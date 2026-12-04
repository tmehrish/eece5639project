from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from level1.config import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "level3.yaml"


@dataclass(frozen=True)
class BaselineConfig:
    window: int = 4
    max_gap_frames: int = 2
    min_speed_px_s: float = 15.0
    min_turn_deg: float = 25.0
    min_velocity_change_px_s: float = 40.0
    noise_multiplier: float = 4.0
    min_event_spacing_frames: int = 5
    min_detected_fraction: float = 0.6

    def __post_init__(self) -> None:
        for name, minimum in (("window", 2), ("max_gap_frames", 1), ("min_event_spacing_frames", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("min_speed_px_s", "min_turn_deg", "min_velocity_change_px_s",
                     "noise_multiplier", "min_detected_fraction"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.min_speed_px_s < 0 or self.min_velocity_change_px_s <= 0 or self.noise_multiplier < 0:
            raise ValueError("speed/noise thresholds must be nonnegative and velocity change must be positive")
        if not 0 <= self.min_turn_deg <= 180 or not 0 <= self.min_detected_fraction <= 1:
            raise ValueError("turn angle must be in [0, 180] and detected fraction in [0, 1]")


@dataclass(frozen=True)
class Settings:
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    tolerance_frames: float = 2.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.tolerance_frames) or self.tolerance_frames < 0:
            raise ValueError("tolerance_frames must be finite and nonnegative")


def load_config(path: str | Path | None = None) -> Settings:
    with open(path or DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict) or set(raw) - {"baseline", "evaluation"}:
        raise ValueError("Level 3 configuration accepts baseline and evaluation sections")
    baseline = raw.get("baseline", {})
    evaluation = raw.get("evaluation", {})
    if not isinstance(baseline, dict) or not isinstance(evaluation, dict):
        raise ValueError("baseline and evaluation must be mappings")
    if set(evaluation) - {"tolerance_frames"}:
        raise ValueError("unknown Level 3 evaluation setting")
    try:
        return Settings(BaselineConfig(**baseline), **evaluation)
    except TypeError as exc:
        raise ValueError(f"invalid Level 3 configuration: {exc}") from exc
