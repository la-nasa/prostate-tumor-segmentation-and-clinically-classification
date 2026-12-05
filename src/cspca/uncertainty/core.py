"""Incertitude, calibration, prédiction conforme et référencement (rapport §3.8, Figure 3.3).

1. MC dropout : T=20 passes avec dropout actif -> p_m ; p̄ = moyenne ; H[p̄] (entropie prédictive) ;
   information mutuelle MI = H[p̄] - mean_m H[p_m] (part épistémique).
2. Température : un paramètre T>0 ajusté sur la VALIDATION (NLL), appliqué au logit de chaque passe.
3. Calibration : intercept (calibration-in-the-large, offset logit), pente, courbe lissée (LOWESS),
   Brier ; ECE à 10 classes d'effectif égal (secondaire, moins biaisée que les classes de largeur égale).
4. Conformal de Mondrian (par classe) ajusté sur le sous-ensemble CALIB : score s = 1 - p̂_y ;
   seuil = k-ième plus petit score, k = ceil((n_c+1)(1-α)) ; on réfère tout cas dont l'ensemble
   ne contient pas exactement une classe.
5. H2 : gain d'AUROC après retrait des 10 % les plus incertains vs moyenne de 1 000 retraits aléatoires.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from ..models.network import set_mc_dropout

EPS = 1e-7


# ----------------------------------------------------------------------------- MC dropout
@torch.no_grad()
def mc_predict(model, x, passes=20):
    """Retourne logits de classification (T,) et carte de probabilité moyenne (si seg)."""
    model.eval()
    set_mc_dropout(model, passes > 1)
    logits, seg = [], 0
    for _ in range(max(1, passes)):
        out = model(x, heads=("seg", "cls"))
        if "cls" in out:
            logits.append(out["cls"].float().cpu())
        if "seg" in out:
            seg = seg + torch.sigmoid(out["seg"].float()).cpu()
    set_mc_dropout(model, False)
    return (torch.stack(logits, 0).squeeze(-1).numpy() if logits else None,
            (seg / max(1, passes)).numpy() if isinstance(seg, torch.Tensor) else None)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def bin_entropy(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def summarize_passes(logit_passes: np.ndarray, temperature: float = 1.0) -> dict:
    """logit_passes : (N, T). Retourne p̄, entropie prédictive, information mutuelle."""
    p = sigmoid(np.atleast_2d(logit_passes) / temperature)
    pbar = p.mean(1)
    H = bin_entropy(pbar)
    return {"p": pbar, "entropy": H, "mi": H - bin_entropy(p).mean(1)}


# ----------------------------------------------------------------------------- température
def fit_temperature(logit_passes: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y, float)

    def nll(logT):
        p = np.clip(summarize_passes(logit_passes, math.exp(logT))["p"], EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(math.exp(r.x))


# ----------------------------------------------------------------------------- calibration
def calibration_metrics(p, y, n_bins=10) -> dict:
    import statsmodels.api as sm
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y, float)
    lp = np.log(p / (1 - p))
    res = {"brier": float(np.mean((p - y) ** 2))}
    try:
        slope_fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        res["slope"] = float(slope_fit.params[1])
        int_fit = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit()
        res["intercept"] = float(int_fit.params[0])
    except Exception as e:  # séparation parfaite, etc.
        res["slope"] = res["intercept"] = float("nan"); res["calib_error"] = str(e)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    res["ece_equal_mass"] = float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)))
    low = sm.nonparametric.lowess(y, p, frac=2 / 3, return_sorted=True)
    res["lowess_curve"] = low.tolist()
    return res


def net_benefit(p, y, thresholds=np.arange(0.05, 0.301, 0.01)) -> list[dict]:
    """Analyse de courbe de décision : NB = TP/n - FP/n * pt/(1-pt), comparé à « tout biopsier »."""
    p, y = np.asarray(p), np.asarray(y)
    n, prev = len(y), y.mean()
    out = []
    for pt in thresholds:
        pos = p >= pt
        tp, fp = np.sum(pos & (y == 1)), np.sum(pos & (y == 0))
        w = pt / (1 - pt)
        out.append({"pt": float(pt), "nb_model": tp / n - fp / n * w, "nb_all": prev - (1 - prev) * w})
    return out


# ----------------------------------------------------------------------------- conformal
def mondrian_thresholds(p_calib, y_calib, alpha=0.10) -> dict:
    """Seuils par classe. Score de non-conformité s = 1 - p̂(classe vraie)."""
    p_calib, y_calib = np.asarray(p_calib), np.asarray(y_calib).astype(int)
    thr = {}
    for c in (0, 1):
        pc = p_calib[y_calib == c]
        s = np.sort(1 - (pc if c == 1 else 1 - pc))
        n = len(s)
        k = math.ceil((n + 1) * (1 - alpha))
        thr[c] = float(s[k - 1]) if 1 <= k <= n else float("inf")
        thr[f"n_{c}"], thr[f"k_{c}"] = n, k
    return thr


def prediction_sets(p, thr) -> np.ndarray:
    """(N, 2) booléen : classe c dans l'ensemble si 1 - p̂_c <= seuil_c."""
    p = np.asarray(p)
    return np.stack([(1 - (1 - p)) <= thr[0], (1 - p) <= thr[1]], 1)


def conformal_report(p, y, thr, groups=None) -> dict:
    sets = prediction_sets(p, thr)
    y = np.asarray(y).astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    rep = {"coverage": float(covered.mean()), "refer_rate": float((size != 1).mean()),
           "empty_rate": float((size == 0).mean()), "both_rate": float((size == 2).mean())}
    for c in (0, 1):
        rep[f"coverage_class{c}"] = float(covered[y == c].mean()) if (y == c).any() else float("nan")
    if groups is not None:
        groups = np.asarray(groups)
        rep["coverage_by_group"] = {str(g): float(covered[groups == g].mean()) for g in np.unique(groups)}
    rep["refer"] = (size != 1)
    return rep


# ----------------------------------------------------------------------------- référencement
def fast_auc(y, s):
    """AUROC par les rangs (Mann–Whitney), O(n log n)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def referral_gain(y, p, u, rate=0.10, n_random=1000, rng=None) -> dict:
    """Statistique H2 : gain(incertitude) - moyenne gain(aléatoire)."""
    rng = rng or np.random.default_rng(0)
    y, p, u = map(np.asarray, (y, p, u))
    n = len(y); k = int(round(rate * n))
    base = fast_auc(y, p)
    keep_u = np.argsort(-u)[k:]
    g_u = fast_auc(y[keep_u], p[keep_u]) - base
    g_r = np.empty(n_random)
    for i in range(n_random):
        keep = rng.permutation(n)[k:]
        g_r[i] = fast_auc(y[keep], p[keep]) - base
    return {"auc_all": base, "gain_uncertainty": g_u, "gain_random_mean": float(np.nanmean(g_r)),
            "stat": g_u - float(np.nanmean(g_r))}


def referral_test(y, p, u, patient_ids, rate=0.10, n_random=1000, n_boot=2000, n_random_boot=100, seed=0) -> dict:
    """Test unilatéral par bootstrap des patients : p = P*(stat <= 0)."""
    rng = np.random.default_rng(seed)
    y, p, u, pid = map(np.asarray, (y, p, u, patient_ids))
    obs = referral_gain(y, p, u, rate, n_random, rng)
    uniq = np.unique(pid)
    idx_of = {q: np.where(pid == q)[0] for q in uniq}
    stats = []
    for _ in range(n_boot):
        sel = np.concatenate([idx_of[q] for q in rng.choice(uniq, len(uniq))])
        stats.append(referral_gain(y[sel], p[sel], u[sel], rate, n_random_boot, rng)["stat"])
    stats = np.array(stats)
    obs.update({"ci95": [float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))],
                "p_one_sided": float(np.nanmean(stats <= 0))})
    return obs


def referral_curve(y, p, u, rates=np.arange(0, 0.51, 0.05)) -> list[dict]:
    order = np.argsort(-np.asarray(u))
    n = len(y)
    return [{"referral_rate": float(r), "auc_retained": fast_auc(np.asarray(y)[order[int(round(r * n)):]],
                                                                 np.asarray(p)[order[int(round(r * n)):]])}
            for r in rates]


def risk_coverage(errors, u) -> dict:
    """Courbe risque–couverture, AURC et excès sur l'ordre oracle (E-AURC)."""
    errors = np.asarray(errors, float)
    n = len(errors)

    def aurc(order):
        e = errors[order]
        risks = np.cumsum(e) / np.arange(1, n + 1)
        return float(risks.mean()), risks

    a, risks = aurc(np.argsort(np.asarray(u)))     # plus confiants d'abord
    a_or, _ = aurc(np.argsort(errors))              # oracle : erreurs en dernier
    return {"aurc": a, "e_aurc": a - a_or, "coverage": (np.arange(1, n + 1) / n).tolist(), "risk": risks.tolist()}


def error_detection_auroc(errors, u) -> float:
    return fast_auc(np.asarray(errors).astype(int), np.asarray(u))
