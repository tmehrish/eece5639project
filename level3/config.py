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
class FitConfig:
    window_radius: int = 8
    candidate_stride: int = 4
    min_support: int = 5
    max_gap_frames: int = 2
    sigma_px: float = 1.0
    penalty_per_parameter: float = 3.0
    min_penalized_gain: float = 8.0
    min_velocity_change_px_s: float = 20.0
    min_event_spacing_frames: int = 6
    min_detected_fraction: float = 0.6
    max_stability_frames: float = 0.75
    max_nfev: int = 60
    max_outlier_fraction: float = 0.25

    def __post_init__(self) -> None:
        for name, minimum in (("window_radius", 1), ("candidate_stride", 1), ("min_support", 4),
                              ("max_gap_frames", 1), ("min_event_spacing_frames", 1), ("max_nfev", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.window_radius < self.min_support + 1:
            raise ValueError("window_radius must exceed min_support for stability refits")
        if self.candidate_stride > self.window_radius - self.min_support + 1:
            raise ValueError("candidate_stride leaves holes between supported windows")
        for name in ("sigma_px", "penalty_per_parameter", "min_penalized_gain",
                     "min_velocity_change_px_s", "min_detected_fraction", "max_stability_frames",
                     "max_outlier_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.sigma_px <= 0 or self.min_velocity_change_px_s <= 0:
            raise ValueError("sigma_px and min_velocity_change_px_s must be positive")
        if not 0 <= self.min_detected_fraction <= 1 or not 0 <= self.max_outlier_fraction < 1:
            raise ValueError("detected fraction must be in [0, 1] and outlier fraction in [0, 1)")


@dataclass(frozen=True)
class Settings:
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    tolerance_frames: float = 2.0
    fit: FitConfig = field(default_factory=FitConfig)

    def __post_init__(self) -> None:
        if not math.isfinite(self.tolerance_frames) or self.tolerance_frames < 0:
            raise ValueError("tolerance_frames must be finite and nonnegative")


def load_config(path: str | Path | None = None) -> Settings:
    with open(path or DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict) or set(raw) - {"baseline", "fit", "evaluation"}:
        raise ValueError("Level 3 configuration accepts baseline, fit and evaluation sections")
    baseline = raw.get("baseline", {})
    fit = raw.get("fit", {})
    evaluation = raw.get("evaluation", {})
    if not all(isinstance(section, dict) for section in (baseline, fit, evaluation)):
        raise ValueError("baseline, fit and evaluation must be mappings")
    if set(evaluation) - {"tolerance_frames"}:
        raise ValueError("unknown Level 3 evaluation setting")
    try:
        return Settings(baseline=BaselineConfig(**baseline), fit=FitConfig(**fit), **evaluation)
    except TypeError as exc:
        raise ValueError(f"invalid Level 3 configuration: {exc}") from exc
