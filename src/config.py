"""Chargement de la configuration, avec surcharges par variables d'environnement."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv est optionnel
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]

_ENV_MAP = {
    "DATA_RAW_DIR": ("paths", "raw_dir"),
    "FOOD_IMAGES_DIR": ("paths", "food_images_dir"),
}


def _deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    if load_dotenv is not None:
        load_dotenv(ROOT / ".env")
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for env, (a, b) in _ENV_MAP.items():
        if os.getenv(env):
            cfg[a][b] = os.environ[env]
    if overrides:
        _deep_update(cfg, overrides)
    for key, value in list(cfg["paths"].items()):
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
    return cfg