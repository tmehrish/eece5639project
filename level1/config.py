from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "level1.yaml"

_REQUIRED = ("paths", "line_width", "bg", "seeds", "image_size")


# Reads the Level 1 YAML config and checks that the required sections exist
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in _REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config {path} is missing sections {missing}")
    return cfg


# Looks up a dotted config key such as bg num_frames
def get(cfg: dict[str, Any], dotted: str, default: Any = ...) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is ...:
                raise KeyError(f"config key not found {dotted}")
            return default
        node = node[part]
    return node


# Resolves a key under paths treating relative paths as relative to the repo root
def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    p = Path(get(cfg, f"paths.{key}"))
    return p if p.is_absolute() else REPO_ROOT / p


# Returns a short stable hash of the config for reproducibility
def config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# Returns the current git commit hash or None outside a repository
def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
