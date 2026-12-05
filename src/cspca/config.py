"""Chargement de la configuration YAML.

Pourquoi : une seule source de vérité pour tous les hyperparamètres (Table B.1),
pour que chaque run soit reproductible et traçable.
Ordre de priorité : argument CLI > variables d'environnement (CSPCA_DATA_ROOT, CSPCA_WORK_DIR,
CSPCA_OUTPUT_DIR) > fichier YAML.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None,
                data_root: str | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    for key, var in (("work_dir", "CSPCA_WORK_DIR"), ("output_dir", "CSPCA_OUTPUT_DIR")):
        if os.environ.get(var) and not (overrides or {}).get("paths", {}).get(key):
            cfg["paths"][key] = os.environ[var]      # ex. Kaggle : /kaggle/working/...
    env_root = os.environ.get("CSPCA_DATA_ROOT")
    if data_root:
        cfg["paths"]["data_root"] = data_root
    elif env_root:
        cfg["paths"]["data_root"] = env_root
    for key in ("work_dir", "output_dir"):
        p = Path(cfg["paths"][key])
        cfg["paths"][key] = str(p if p.is_absolute() else (ROOT / p).resolve())
    return cfg


def save_config(cfg: dict, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
