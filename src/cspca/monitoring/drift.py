"""Surveillance de DÉRIVE des données et des prédictions (MLOps : monitoring en production).

Quoi : compare la distribution des caractéristiques d'un nouveau lot d'examens (ex. hôpital camerounais,
  nouveau scanner) à celle de l'entraînement (PI-CAI) : géométrie d'acquisition (épaisseur de coupe, pixel),
  intensité ADC (unités physiques, donc comparables entre sites), volume de glande, et sorties du modèle
  (probabilité, entropie).
Pourquoi : un modèle n'est fiable que sur des données proches de celles d'entraînement. Une dérive importante
  (ex. coupes de 5 mm au lieu de 3 mm, ADC décalé par un autre protocole de diffusion, entropie moyenne qui monte)
  doit déclencher une revue AVANT d'utiliser les prédictions — c'est l'objectif de transfert du mémoire.
Comment :
  - PSI (Population Stability Index) sur k classes de quantiles de la référence (k adaptatif, D-34) : mesure
    l'AMPLEUR de la dérive (seuils usuels en scoring : 0,10 et 0,25) ;
  - test de Kolmogorov–Smirnov à deux échantillons, p-values corrigées par Holm sur les caractéristiques : dit si
    la différence est RÉELLE et non due au hasard d'un petit échantillon ;
  - niveau (D-37) : « stable » si KS n'est pas significatif après Holm (quelle que soit la valeur du PSI, qui est
    biaisé vers le haut avec peu d'examens : seul, il signalait une dérive « modérée » dans 36 à 60 % des lots
    sans aucune dérive) ; sinon « modérée » si PSI > 0,10 et « MAJEURE » si PSI > 0,25 ; « indéterminé » si
    moins de 2 examens. Le taux de fausse alerte est ainsi borné par α = 5 % pour l'ensemble des caractéristiques ;
  - alternatives : MMD / classifieur domaine-vs-domaine (plus puissants, mais demandent plus d'examens que
    les quelques dizaines attendues localement), divergence KL (instable avec peu d'examens).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DEFAULT_FEATURES = ["spacing_x", "spacing_z", "adc_median_gland", "adc_p10_gland", "gland_volume_ml",
                    "p_cspca", "entropy"]


def psi(ref, new, bins: int | None = None, eps: float = 1e-4) -> float:
    """PSI sur des classes de quantiles de la référence.

    Biais de petit échantillon : même sans dérive, E[PSI] ≈ (k − 1)(1/n_ref + 1/n_new) (k classes). Avec 40 examens
    et 10 classes, ≈ 0,25 = seuil « majeur » ! D'où k adaptatif : k = min(10, max(2, n_new // 10))."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    ref, new = ref[np.isfinite(ref)], new[np.isfinite(new)]
    if len(ref) < 2 or len(new) < 1:
        return float("nan")
    bins = bins or min(10, max(2, len(new) // 10))
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                     # caractéristique constante dans la référence (ex. épaisseur 3 mm)
        return float(0.0 if np.allclose(new, ref[0]) else np.inf)
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + eps
    n = np.histogram(new, edges)[0] / len(new) + eps
    return float(np.sum((n - r) * np.log(n / r)))


def drift_report(ref: pd.DataFrame, new: pd.DataFrame, features=None, alpha: float = 0.05) -> pd.DataFrame:
    from ..eval.metrics import holm
    feats = [f for f in (features or DEFAULT_FEATURES) if f in ref and f in new]
    rows = []
    for f in feats:
        a, b = ref[f].dropna().values, new[f].dropna().values
        p = ks_2samp(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        k = min(10, max(2, len(b) // 10))
        rows.append({"feature": f, "ref_median": np.median(a) if len(a) else np.nan,
                     "new_median": np.median(b) if len(b) else np.nan, "psi": psi(a, b),
                     "psi_null": (k - 1) * (1 / max(len(a), 1) + 1 / max(len(b), 1)),   # E[PSI] sans dérive
                     "ks_p": p, "n_ref": len(a), "n_new": len(b)})
    df = pd.DataFrame(rows)
    if len(df):
        adj = holm({r.feature: r.ks_p for r in df.itertuples() if r.ks_p == r.ks_p}, alpha)
        df["ks_reject_holm"] = df.feature.map(lambda f: bool(adj.get(f, {}).get("reject", False)))
        mag = pd.cut(df.psi.replace(np.inf, 99), [-np.inf, 0.10, 0.25, np.inf],
                     labels=["stable", "modérée", "MAJEURE"]).astype(str)
        df["level"] = np.where(df.ks_p.isna(), "indéterminé", np.where(df.ks_reject_holm, mag, "stable"))
    return df
