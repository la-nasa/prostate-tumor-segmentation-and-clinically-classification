"""Découpage par patient et simulation de la pénurie d'annotations (rapport §3.4, Figure 3.2).

Schéma :
1. 5 folds externes, stratifiés par (centre x statut csPCa de l'examen index), groupés par patient.
2. Pour chaque fold test k, les 4 autres folds = partition d'entraînement, divisée PAR PATIENT en
   train (80 %), val (10 %) et calib (10 %), avec la même stratification.
   - train : tout ce qui apprend des images (SSL, supervision, mean teacher) ;
   - val   : température, seuil de décision, contrôle du filtre d'entropie, suivi ;
   - calib : seuils conformal UNIQUEMENT ;
   - test  : utilisé une seule fois.
3. Masques : dans train et val, chaque examen reçoit un rang aléatoire DANS sa strate
   (centre x statut) ; il garde son masque à la fraction f si (rang + 0.5)/n_strate < f.
   => tirages emboîtés (5 % ⊂ 10 % ⊂ 20 % ⊂ 50 %) et ~28 % de positifs parmi les masqués.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def _patient_table(df: pd.DataFrame) -> pd.DataFrame:
    idx = df[df.is_index == 1][["patient_id", "center", "cspca"]].copy()
    idx["stratum"] = idx["center"].astype(str) + "_" + idx["cspca"].astype(str)
    return idx.reset_index(drop=True)


def _safe_stratify(labels: pd.Series, n_splits: int) -> pd.Series:
    """Fusionne les strates trop petites pour qu'aucune n'ait moins de n_splits membres."""
    counts = labels.value_counts()
    small = counts[counts < n_splits].index
    return labels.where(~labels.isin(small), "rare")


def make_outer_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 2026) -> dict[str, int]:
    pts = _patient_table(df)
    strat = _safe_stratify(pts["stratum"], n_folds)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = {}
    for k, (_, test_idx) in enumerate(skf.split(pts, strat)):
        for pid in pts.loc[test_idx, "patient_id"]:
            fold_of[pid] = k
    return fold_of


def make_inner_split(patients: pd.DataFrame, fractions: dict, seed: int) -> dict[str, str]:
    """Partition par patient train/val/calib stratifiée."""
    strat = _safe_stratify(patients["stratum"], 3)
    p_train, p_rest = train_test_split(patients, test_size=1 - fractions["train"],
                                       stratify=strat, random_state=seed)
    rel_val = fractions["val"] / (fractions["val"] + fractions["calib"])
    strat_rest = _safe_stratify(p_rest["stratum"], 2)
    p_val, p_cal = train_test_split(p_rest, train_size=rel_val, stratify=strat_rest, random_state=seed + 1)
    out = {pid: "train" for pid in p_train.patient_id}
    out.update({pid: "val" for pid in p_val.patient_id})
    out.update({pid: "calib" for pid in p_cal.patient_id})
    return out


def mask_quantiles(sub: pd.DataFrame, seed: int) -> pd.Series:
    """Quantile aléatoire (rang+0.5)/n dans chaque strate centre x statut de l'EXAMEN."""
    rng = np.random.default_rng(seed)
    q = pd.Series(np.nan, index=sub.index)
    strata = sub["center"].astype(str) + "_" + sub["cspca"].astype(str)
    for _, g in sub.groupby(strata):
        perm = rng.permutation(len(g))
        q.loc[g.index] = (perm + 0.5) / len(g)
    return q


def make_splits(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Retourne une table longue : une ligne par (fold, examen) avec subset et quantiles de masque."""
    sp, seed = cfg["splits"], cfg["data"]["seed"]
    fold_of = make_outer_folds(df, sp["n_folds"], seed)
    pts = _patient_table(df)
    rows = []
    for k in range(sp["n_folds"]):
        test_p = {p for p, f in fold_of.items() if f == k}
        inner = make_inner_split(pts[~pts.patient_id.isin(test_p)], sp["inner"], seed + 100 * k)
        sub = df[["case_id", "patient_id", "center", "cspca", "is_index", "alt_index",
                  "histology_verified", "mask_source"]].copy()
        sub["fold"] = k
        sub["subset"] = sub["patient_id"].map(lambda p: "test" if p in test_p else inner.get(p))
        for d in range(sp["n_draws"]):
            col = f"mask_q_draw{d}"
            sub[col] = np.nan
            for s in ("train", "val"):
                m = sub.subset == s
                sub.loc[m, col] = mask_quantiles(sub[m], seed + 1000 * k + 10 * d + (s == "val"))
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    if out["subset"].isna().any():
        raise RuntimeError("Des examens n'ont reçu aucun sous-ensemble.")
    return out


def has_mask(splits: pd.DataFrame, fraction: float, draw: int = 0) -> pd.Series:
    """Booléen : l'examen garde-t-il son masque pour la fraction f (f>=1 -> f_max, tous les masques)."""
    q = splits[f"mask_q_draw{draw}"]
    if fraction >= 1.0:
        return splits.subset.isin(["train", "val"])
    return q.notna() & (q < fraction)


def check_no_leak(splits: pd.DataFrame) -> None:
    """Aucun patient ne doit apparaître dans deux sous-ensembles d'un même fold, ni dans 2 folds test."""
    for k, g in splits.groupby("fold"):
        n = g.groupby("patient_id")["subset"].nunique()
        if (n > 1).any():
            raise AssertionError(f"Fuite patient dans le fold {k}: {list(n[n > 1].index)[:5]}")
    t = splits[splits.subset == "test"].groupby("patient_id")["fold"].nunique()
    if (t > 1).any():
        raise AssertionError("Un patient est dans plusieurs folds test.")
    n_test = splits[splits.subset == "test"].groupby("patient_id").ngroups
    if n_test != splits.patient_id.nunique():
        raise AssertionError("Chaque patient doit être testé exactement une fois.")
