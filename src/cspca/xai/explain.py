"""Explicabilité et évaluation des explications (rapport §3.9).

Méthodes (cible = logit csPCa de l'examen, modèle en mode eval, dropout désactivé) :
- Grad-CAM : poids α_k = moyenne spatiale de ∂y/∂A_k sur le DERNIER niveau ; carte = ReLU(Σ α_k A_k).
- LayerCAM : carte = ReLU(Σ_k ReLU(∂y/∂A_k) ⊙ A_k) sur les 3 niveaux les plus profonds,
  chaque carte ramenée à la résolution d'entrée et normalisée, fusion par MAXIMUM.
- Integrated Gradients : (x - x0) ⊙ moyenne des gradients sur 64 points du chemin x0 -> x ;
  deux références : volume nul et copie fortement floutée.
Toutes les cartes sont normalisées dans [0, 1]. Elles montrent où la sortie est SENSIBLE, pas pourquoi.

Évaluation :
- localisation : pointing game ; part de l'attribution positive dans le masque (masques dilatés/érodés de 2 mm) ;
- fidélité : courbes de suppression/insertion par pas de 1 %, deux stratégies de remplacement
  (flou local ; imputation linéaire bruitée 3D de type ROAD) — conclusion retenue seulement si elle tient sous les deux ;
- test de randomisation en cascade des paramètres : réussite si médiane |ρ_Spearman| < 0.3 ET borne
  supérieure IC95 bootstrap < 0.5.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, sparse, stats
from scipy.sparse.linalg import cg


def _norm01(a: np.ndarray) -> np.ndarray:
    a = np.maximum(a, 0)
    m = a.max()
    return a / m if m > 0 else a


def _forward_feats(model, x):
    model.eval()
    out = model(x, return_features=True)
    for f in out["features"]:
        f.retain_grad()
    out["cls"].sum().backward()
    return out


def gradcam(model, x) -> np.ndarray:
    x = x.clone().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    out = _forward_feats(model, x)
    A = out["features"][-1]
    w = A.grad.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((w * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
    return _norm01(cam[0, 0].detach().cpu().numpy())


def layercam(model, x, n_levels=3) -> np.ndarray:
    model.zero_grad(set_to_none=True)
    out = _forward_feats(model, x)
    maps = []
    for A in out["features"][-n_levels:]:
        cam = F.relu((F.relu(A.grad) * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
        maps.append(_norm01(cam[0, 0].detach().cpu().numpy()))
    return _norm01(np.maximum.reduce(maps))


def blurred(x: torch.Tensor, sigma_vox=(1.0, 6.0, 6.0)) -> torch.Tensor:
    arr = x.detach().cpu().numpy()
    out = np.stack([[ndimage.gaussian_filter(arr[b, c], sigma_vox) for c in range(arr.shape[1])]
                    for b in range(arr.shape[0])])
    return torch.from_numpy(out).to(x)


def integrated_gradients(model, x, baseline=None, steps=64) -> np.ndarray:
    model.eval()
    baseline = torch.zeros_like(x) if baseline is None else baseline
    total = torch.zeros_like(x)
    for a in (torch.arange(steps, dtype=x.dtype, device=x.device) + 0.5) / steps:
        xi = (baseline + a * (x - baseline)).requires_grad_(True)
        y = model(xi)["cls"].sum()
        g, = torch.autograd.grad(y, xi)
        total += g
    attr = ((x - baseline) * total / steps).sum(1)[0]
    return _norm01(attr.detach().cpu().numpy())


# ----------------------------------------------------------------------------- localisation
def pointing_game(attr, mask, tolerance_mm=0.0, spacing_zyx=(3.0, 0.5, 0.5)) -> bool:
    m = mask > 0
    if tolerance_mm > 0:
        m = ndimage.distance_transform_edt(~m, sampling=spacing_zyx) <= tolerance_mm
    return bool(m.flat[int(np.argmax(attr))])


def energy_in_mask(attr, mask, spacing_zyx=(3.0, 0.5, 0.5)) -> dict:
    a = np.maximum(attr, 0); tot = a.sum()
    m = mask > 0
    dil = ndimage.distance_transform_edt(~m, sampling=spacing_zyx) <= 2.0
    ero = ndimage.distance_transform_edt(m, sampling=spacing_zyx) > 2.0
    f = lambda mm: float(a[mm].sum() / tot) if tot > 0 else float("nan")
    return {"energy": f(m), "energy_dilated2mm": f(dil), "energy_eroded2mm": f(ero)}


# ----------------------------------------------------------------------------- remplacement
def road_impute(vol: np.ndarray, removed: np.ndarray, noise_sd=0.01, rng=None) -> np.ndarray:
    """Imputation linéaire bruitée 3D : chaque voxel retiré = moyenne de ses 26 voisins,
    résolue CONJOINTEMENT (système creux) pour tous les voxels retirés, + bruit gaussien faible."""
    rng = rng or np.random.default_rng(0)
    Z, Y, X = vol.shape
    rem_idx = np.flatnonzero(removed)
    if len(rem_idx) == 0:
        return vol.copy()
    pos = -np.ones(vol.size, np.int64); pos[rem_idx] = np.arange(len(rem_idx))
    zz, yy, xx = np.unravel_index(rem_idx, vol.shape)
    rows, cols, vals = [], [], []
    b = np.zeros(len(rem_idx)); deg = np.zeros(len(rem_idx))
    flat = vol.ravel()
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                nz, ny, nx = zz + dz, yy + dy, xx + dx
                ok = (nz >= 0) & (nz < Z) & (ny >= 0) & (ny < Y) & (nx >= 0) & (nx < X)
                nb = np.ravel_multi_index((nz[ok], ny[ok], nx[ok]), vol.shape)
                deg[ok] += 1
                unk = pos[nb] >= 0
                ii = np.flatnonzero(ok)
                rows.append(ii[unk]); cols.append(pos[nb[unk]]); vals.append(-np.ones(unk.sum()))
                np.add.at(b, ii[~unk], flat[nb[~unk]])
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(rem_idx),) * 2) + sparse.diags(deg)
    sol, _ = cg(A, b, maxiter=200)
    out = flat.copy().astype(np.float64)
    out[rem_idx] = sol + rng.normal(0, noise_sd, len(rem_idx))
    return out.reshape(vol.shape).astype(vol.dtype)


def replace(x: np.ndarray, removed: np.ndarray, strategy: str, blurred_x: np.ndarray | None = None) -> np.ndarray:
    """x : (C,Z,Y,X). strategy ∈ {"blur", "road"}."""
    out = x.copy()
    if strategy == "blur":
        out[:, removed] = blurred_x[:, removed]
    elif strategy == "road":
        for c in range(x.shape[0]):
            out[c] = road_impute(x[c], removed)
    else:
        raise ValueError(strategy)
    return out


@torch.no_grad()
def deletion_insertion(model, x: torch.Tensor, attr: np.ndarray, strategy="blur", steps=100,
                       region: np.ndarray | None = None) -> dict:
    """Courbes de suppression (MoRF) et d'insertion ; AUC de la probabilité csPCa vs fraction."""
    model.eval()
    xn = x[0].cpu().numpy()
    bx = blurred(x)[0].cpu().numpy()
    region = np.ones(attr.shape, bool) if region is None else region
    cand = np.flatnonzero(region)
    order = cand[np.argsort(-attr.ravel()[cand])]
    fr = np.linspace(0, 1, steps + 1)
    prob = lambda arr: float(torch.sigmoid(model(torch.from_numpy(arr)[None].to(x))["cls"]).item())
    dele, ins = [], []
    base_removed_all = np.zeros(attr.size, bool); base_removed_all[cand] = True
    for f in fr:
        k = int(round(f * len(order)))
        rem = np.zeros(attr.size, bool); rem[order[:k]] = True
        dele.append(prob(replace(xn, rem.reshape(attr.shape), strategy, bx)))
        rem_ins = base_removed_all.copy(); rem_ins[order[:k]] = False   # on réinsère les plus pertinents
        ins.append(prob(replace(xn, rem_ins.reshape(attr.shape), strategy, bx)))
    auc = lambda c: float(np.trapezoid(c, fr))
    return {"deletion_auc": auc(dele), "insertion_auc": auc(ins), "deletion": dele, "insertion": ins}


# ----------------------------------------------------------------------------- randomisation
def cascading_randomisation(model, x, method, seed=0) -> list[dict]:
    """Randomise les couches de la sortie vers l'entrée ; corrélation de Spearman avec la carte d'origine."""
    torch.manual_seed(seed)
    ref = method(model, x).ravel()
    m = copy.deepcopy(model)
    layers = [mod for mod in m.modules() if isinstance(mod, (torch.nn.Conv3d, torch.nn.ConvTranspose3d, torch.nn.Linear))]
    res = []
    for i, layer in enumerate(reversed(layers)):
        layer.reset_parameters()
        if i % max(1, len(layers) // 8) == 0 or i == len(layers) - 1:
            rho = stats.spearmanr(ref, method(m, x).ravel()).statistic
            res.append({"n_randomised": i + 1, "spearman": float(np.nan_to_num(rho))})
    return res


def randomisation_pass(final_rhos, median_max=0.3, upper_max=0.5, n_boot=2000, seed=0) -> dict:
    a = np.abs(np.asarray(final_rhos, float))
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(a, len(a))) for _ in range(n_boot)]
    med, up = float(np.median(a)), float(np.percentile(meds, 97.5))
    return {"median_abs_rho": med, "upper95": up, "pass": bool(med < median_max and up < upper_max)}
