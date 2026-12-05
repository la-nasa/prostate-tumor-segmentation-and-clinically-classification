"""Fonctions partagées par les scripts : chemins des fichiers, construction des pools d'examens."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data.splits import has_mask


def work(cfg) -> Path:
    return Path(cfg["paths"]["work_dir"])


def outputs(cfg) -> Path:
    return Path(cfg["paths"]["output_dir"])


def npz_path(cfg, case_id) -> str:
    return str(work(cfg) / "preprocessed" / f"{case_id}.npz")


def run_dir(cfg, exp: str, fold: int, fraction: float, draw: int = 0) -> Path:
    tag = "fmax" if fraction >= 1 else f"f{int(round(fraction * 100)):02d}"
    return outputs(cfg) / "runs" / exp / tag / f"draw{draw}" / f"fold{fold}"


def ssl_dir(cfg, fold: int) -> Path:
    return outputs(cfg) / "ssl" / f"fold{fold}"


def load_tables(cfg):
    cases = pd.read_csv(work(cfg) / "cases.csv", dtype={"patient_id": str, "study_id": str})
    splits = pd.read_csv(work(cfg) / "splits.csv", dtype={"patient_id": str})
    return cases, splits


def items(cfg, sub: pd.DataFrame, masked: pd.Series | None = None) -> list[dict]:
    masked = masked if masked is not None else pd.Series(False, index=sub.index)
    return [{"case_id": r.case_id, "path": npz_path(cfg, r.case_id), "cspca": int(r.cspca),
             "has_mask": bool(masked.loc[i])} for i, r in sub.iterrows()]


def fold_pools(cfg, splits: pd.DataFrame, fold: int, fraction: float, draw: int = 0) -> dict:
    s = splits[splits.fold == fold].copy()
    m = has_mask(s, fraction, draw)
    tr = s.subset == "train"
    return {
        "labeled": items(cfg, s[tr & m], m[tr & m]),
        "unlabeled": items(cfg, s[tr & ~m], m[tr & ~m]),
        "train_all": items(cfg, s[tr]),
        "val_masked": items(cfg, s[(s.subset == "val") & m], m[(s.subset == "val") & m]),
        "val": items(cfg, s[s.subset == "val"]),
        "calib": items(cfg, s[s.subset == "calib"]),
        "test": items(cfg, s[s.subset == "test"]),
    }
