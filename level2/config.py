from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from level1.config import REPO_ROOT, config_hash, get, git_commit
from level1.config import load_config as load_level1_config
from level1.config import resolve_path as level1_resolve_path

DEFAULT_CONFIG = REPO_ROOT / "configs" / "level2.yaml"
SPLITS_FILE = REPO_ROOT / "configs" / "splits.yaml"

_REQUIRED = ("paths", "fps", "detector", "kalman", "tracker")
_FROM_LEVEL1 = {"tracknet_root": "tracknet_root", "level1_outputs_dir": "outputs_dir"}

__all__ = ["load_config", "load_level1_config", "get", "resolve_path", "config_hash", "git_commit", "load_splits"]


# Reads the Level 2 YAML config and checks that the required sections exist
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in _REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config {path} is missing sections {missing}")
    return cfg


# Resolves a key under paths and falls back to the Level 1 config when the value is null
def resolve_path(cfg: dict[str, Any], key: str, level1_cfg: dict[str, Any] | None = None) -> Path:
    value = get(cfg, f"paths.{key}", None)
    if value is None and key in _FROM_LEVEL1:
        return level1_resolve_path(level1_cfg or load_level1_config(), _FROM_LEVEL1[key])
    if value is None:
        raise KeyError(f"config key not found paths.{key}")
    p = Path(value)
    return p if p.is_absolute() else REPO_ROOT / p


# Turns a game entry such as 7 or game7 or 7-10 into game folder names
def _game_names(entry: Any) -> list[str]:
    if isinstance(entry, int):
        return [f"game{entry}"]
    s = str(entry).strip().lower().replace("game", "")
    if "-" in s:
        a, b = s.split("-")
        return [f"game{i}" for i in range(int(a), int(b) + 1)]
    return [f"game{int(s)}"]


# Reads configs/splits.yaml into split name to game folder names accepting lists or ranges of games
def load_splits(path: str | Path | None = None) -> dict[str, list[str]]:
    with open(path or SPLITS_FILE) as f:
        raw = yaml.safe_load(f) or {}
    if "splits" in raw and isinstance(raw["splits"], dict):
        raw = raw["splits"]
    out = {}
    for name, val in raw.items():
        if isinstance(val, dict):
            val = val.get("games")
        if val is None:
            continue
        items = val if isinstance(val, list) else [val]
        try:
            out[name] = [g for e in items for g in _game_names(e)]
        except ValueError:
            continue
    if not out:
        raise ValueError(f"could not read any game lists from {path or SPLITS_FILE}")
    return out
