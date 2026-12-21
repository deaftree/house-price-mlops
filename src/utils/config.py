"""Manajemen konfigurasi: load YAML + helper path absolut."""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Baca config. Bisa dioverride lewat env var HP_CONFIG_PATH."""
    path = path or os.getenv("HP_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    if not Path(path).exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path}")
    cfg = _load(str(path))
    # Docker: model disimpan di volume terpisah supaya tidak bentrok dengan model dari laptop
    model_dir = os.getenv("HP_MODEL_DIR")
    if model_dir:
        cfg = copy.deepcopy(cfg)
        cfg["paths"]["model_dir"] = model_dir
        cfg["paths"]["metrics_file"] = str(Path(model_dir) / "metrics.json")
    return cfg


def resolve_path(relative: str | os.PathLike) -> Path:
    """Ubah path relatif config menjadi path absolut dari root proyek."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p
