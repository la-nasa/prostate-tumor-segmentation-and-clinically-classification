"""Métriques et tests statistiques (rapport §3.10, Table D.1).

Segmentation : Dice et HD95 sur les examens index POSITIFS (union des lésions ; prédiction vide = Dice 0).
Détection : sensibilité FROC à 0.5 et 1 FP/cas, AP lésionnelle — critère IoU >= 0.1 de picai_eval.
  -> utiliser picai_eval (officiel) si installé ; `detection_metrics_simple` est une version de
     secours pédagogique/tests, PAS celle à rapporter dans le mémoire.
Classification : AUROC, AP ; seuil fixé sur la validation à 90 % de sensibilité.
Tests : Wilcoxon apparié (H1a, H3), DeLong apparié (H1b), Holm–Bonferroni (famille de 6),
bootstrap des patients (2 000) pour les IC à 95 % des différences appariées.
Puissance : demi-largeur et différence détectable (H1a), Hanley–McNeil (H1b).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, stats
from sklearn.metrics import average_precision_score, roc_auc_score


# ----------------------------------------------------------------------------- segmentation
def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    pred, ref = pred > 0, ref > 0
    s = pred.sum() + ref.sum()
    return 1.0 if s == 0 else float(2 * (pred & ref).sum() / s)


def _surface(m):
    return m & ~ndimage.binary_erosion(m)


def hd95(pred, ref, spacing_zyx=(3.0, 0.5, 0.5)) -> float:
    """Distance de Hausdorff au 95e percentile (mm) ; NaN si une des deux structures est vide."""
    pred, ref = pred > 0, ref > 0
    if not pred.any() or not ref.any():
        return float("nan")
    sp, sr = _surface(pred), _surface(ref)
    dt_r = ndimage.distance_transform_edt(~sr, sampling=spacing_zyx)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing_zyx)
    d = np.concatenate([dt_r[sp], dt_p[sr]])
    return float(np.percentile(d, 95))


# ----------------------------------------------------------------------------- détection (secours)
def lesion_candidates(prob: np.ndarray, threshold=0.1):
    """Composantes connexes de prob>threshold ; confiance = max de la composante."""
    lab, n = ndimage.label(prob > threshold)
    return [(lab == i, float(prob[lab == i].max())) for i in range(1, n + 1)]


def detection_metrics_simple(probs: list, refs: list, iou_hit=0.1) -> dict:
    """FROC/AP simplifiés (IoU >= 0.1). Pour le mémoire : picai_eval.evaluate()."""
    dets, n_les = [], 0
    for prob, ref in zip(probs, refs):
        lab, n = ndimage.label(ref > 0)
        n_les += n
        refs_l = [lab == i for i in range(1, n + 1)]
        used = set()
        for cand, conf in sorted(lesion_candidates(prob), key=lambda t: -t[1]):
            hit = None
            for j, r in enumerate(refs_l):
                if j in used:
                    continue
                iou = (cand & r).sum() / max(1, (cand | r).sum())
                if iou >= iou_hit:
                    hit = j; break
            if hit is not None:
                used.add(hit)
            dets.append((conf, hit is not None))
    n_cases = len(probs)
    dets.sort(key=lambda t: -t[0])
    tp = np.cumsum([d[1] for d in dets]); fp = np.cumsum([not d[1] for d in dets])
    sens = tp / max(1, n_les); fppc = fp / max(1, n_cases)
    out = {"n_lesions": n_les}
    for t in (0.5, 1.0):
        ok = fppc <= t
        out[f"sens_at_{t}fp"] = float(sens[ok].max()) if ok.any() else 0.0
    prec = tp / np.maximum(1, tp + fp)
    out["ap"] = float(np.sum(np.diff(np.concatenate([[0], sens])) * prec)) if len(dets) else 0.0
    return out


# ----------------------------------------------------------------------------- classification
def threshold_at_sensitivity(y_val, p_val, target=0.90) -> float:
    pos = np.sort(np.asarray(p_val)[np.asarray(y_val) == 1])
    if len(pos) == 0:
        return 0.5
    # k = nombre maximal de positifs laissés sous le seuil. Le + 1e-9 neutralise l'erreur d'arrondi flottant :
    # (1 − 0,9) × 30 = 2,9999999999999996 donnerait k = 2 (sensibilité 93 %) au lieu de 3 (90 %) — D-37.
    k = int(np.floor((1 - target) * len(pos) + 1e-9))
    return float(pos[min(k, len(pos) - 1)])


def operating_point(y, p, thr) -> dict:
    y, pred = np.asarray(y).astype(int), (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    f = lambda a, b: a / (a + b) if (a + b) else float("nan")
    return {"threshold": thr, "sensitivity": f(tp, fn), "specificity": f(tn, fp), "ppv": f(tp, fp), "npv": f(tn, fn),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def classification_metrics(y, p) -> dict:
    return {"auroc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
            "n": int(len(y)), "n_pos": int(np.sum(y))}


def fast_auc_diff(y, p1, p2) -> float:
    try:
        return float(roc_auc_score(y, p1) - roc_auc_score(y, p2))
    except ValueError:  # échantillon bootstrap sans l'une des classes
        return float("nan")


# ----------------------------------------------------------------------------- DeLong
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong_paired(y, p1, p2) -> dict:
    """Test de DeLong pour deux AUROC corrélées (algorithme rapide de Sun & Xu, 2014)."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2])
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": float(aucs[0] - aucs[1]), "z": float(z),
            "p_one_sided": float(1 - stats.norm.cdf(z)), "p_two_sided": float(2 * (1 - stats.norm.cdf(abs(z))))}


# ----------------------------------------------------------------------------- tests et IC
def wilcoxon_paired(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    r = stats.wilcoxon(a, b, alternative="greater", zero_method="wilcox")
    return {"mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "p_one_sided": float(r.pvalue), "n": len(d)}


def bootstrap_paired(stat_fn, groups, n_boot=2000, seed=0) -> list[float]:
    """IC 95 % percentile ; stat_fn(indices) ; rééchantillonnage des PATIENTS."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    vals = [stat_fn(np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])) for _ in range(n_boot)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def holm(pvals: dict, alpha=0.05) -> dict:
    """Holm–Bonferroni : contrôle du FWER à alpha. Retourne seuils et décisions."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for i, (k, p) in enumerate(items):
        level = alpha / (m - i)
        reject = (not stop) and p <= level
        stop = stop or not reject
        out[k] = {"p": float(p), "holm_level": level, "reject": bool(reject)}
    return out


# ----------------------------------------------------------------------------- puissance
def detectable_mean_diff(sd=0.20, n=419, alpha=0.05 / 6, power=0.80) -> dict:
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return {"half_width_95": float(1.96 * sd / np.sqrt(n)), "detectable": float((za + zb) * sd / np.sqrt(n))}


def hanley_mcneil_se(auc, n_pos, n_neg):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return np.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg))


def detectable_auc_diff(auc=0.80, n_pos=419, n_neg=1057, r=0.6, alpha=0.05 / 6, power=0.80) -> float:
    se = hanley_mcneil_se(auc, n_pos, n_neg)
    se_diff = np.sqrt(2 * se ** 2 * (1 - r))
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se_diff)
