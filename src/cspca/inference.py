"""Inférence de DÉPLOIEMENT sur un examen brut (T2W, ADC, HBV) — usage hôpital, CPU, données qui restent locales.

Quoi : examen .mha/.nii.gz → probabilité csPCa calibrée, incertitude (entropie, information mutuelle), ensemble
  conforme {0}/{1}/{0,1}, décision (positif / négatif / RÉFÉRER à un radiologue), carte de probabilité lésionnelle
  dans l'espace de la T2W d'origine (NIfTI lisible dans 3D Slicer / ITK-SNAP), et caractéristiques pour la
  surveillance de dérive (monitoring/drift.py).
Pourquoi un module séparé du pipeline de recherche : en clinique il n'y a ni masque de glande IA, ni label ; le
  modèle doit tout faire seul, de façon déterministe et traçable (version du modèle, empreinte du code).
Comment :
  1. ensemble des 5 modèles de fold d'une même configuration (moyenne des probabilités : réduit la variance) ;
     chaque modèle garde SA température (VAL), SON seuil à 90 % de sensibilité (VAL) et SES seuils conformal (CALIB) ;
  2. glande : masque fourni (--gland) OU localisée par le décodeur zonal du modèle lui-même (2 passes :
     recadrage central → zones PZ ∪ TZ → recadrage final autour de la glande prédite) ;
  3. MC dropout (T passes) → p̄, entropie, information mutuelle ;
  4. RÉFÉRER si l'ensemble conforme n'est pas un singleton pour la majorité des modèles, ou si l'entropie
     dépasse le seuil de référencement (quantile 90 % de l'entropie en VAL = 10 % des cas référés, §3.9),
     ou si la glande prédite n'est pas fiable (localisation échouée ou volume hors de [10, 300] mL — D-37).
Budget de passes (D-37) : un ensemble de K modèles fait ⌈20/K⌉ passes MC par modèle (≥ 4), soit ≈ 20 passes au
  total comme un modèle seul ; la calibration de chaque modèle (température, seuils, entropie de référencement) est
  recalculée sur VAL/CALIB avec CE MÊME nombre de passes, pour que les seuils restent cohérents.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from .data.dataset import pad_to, unpad
from .data.preprocess import bbox_with_margin, read_image, resample_like, resample_to_spacing, zscore_in_mask
from .eval import metrics as M
from .models.network import TOTAL_STRIDE, build_model
from .train.experiments import get_experiment
from .uncertainty import core as U


# ----------------------------------------------------------------------------- calibration par fold
def member_passes(cfg: dict, n_members: int) -> int:
    """Passes MC par modèle d'un ensemble : budget total ≈ mc_passes (20), au moins 4 par modèle (D-37)."""
    return max(4, int(np.ceil(cfg["uncertainty"]["mc_passes"] / max(1, n_members))))


def fold_calibration(rd: Path, cfg: dict, passes: int | None = None) -> dict:
    """Température (VAL), seuil à 90 % de sensibilité (VAL), seuils conformal (CALIB), seuil d'entropie (VAL).
    passes = nombre de passes MC utilisées en déploiement : on ne garde que les `passes` premières passes
    enregistrées dans logits.npz, pour que la calibration corresponde exactement à l'usage."""
    pred = pd.read_csv(rd / "predictions.csv", dtype={"case_id": str})
    lg = np.load(rd / "logits.npz")
    val, cal = pred[pred.subset == "val"], pred[pred.subset == "calib"]
    if len(lg.files) == 0:     # modèle sans tête de classification (B1p/B4) : score = max de la carte
        return {"T": 1.0, "thr": M.threshold_at_sensitivity(val.cspca, val.seg_max), "conf": None, "H_refer": None}
    L = lambda ids: np.stack([np.atleast_1d(lg[c])[:passes] for c in ids])
    T = U.fit_temperature(L(val.case_id), val.cspca.values)
    sv = U.summarize_passes(L(val.case_id), T)
    pc = U.summarize_passes(L(cal.case_id), T)["p"]
    return {"T": T, "thr": M.threshold_at_sensitivity(val.cspca.values, sv["p"], cfg["stats"]["val_sensitivity_target"]),
            "conf": U.mondrian_thresholds(pc, cal.cspca.values, cfg["uncertainty"]["conformal_alpha"]),
            "H_refer": float(np.quantile(sv["entropy"], 1 - cfg["uncertainty"]["referral_rate"]))}


def load_ensemble(family: Path, cfg: dict, exp_name: str, device="cpu", passes: int | None = None) -> list[dict]:
    """family = outputs/runs/<exp>/<f>/draw<d> ; charge chaque fold*/model_final.pt + sa calibration.
    passes = passes MC par modèle (défaut : member_passes) ; la calibration est faite avec ce même nombre."""
    exp = get_experiment(exp_name)
    rds = [rd for rd in sorted(Path(family).glob("fold*")) if (rd / "model_final.pt").exists()]
    P = passes or member_passes(cfg, len(rds))
    members = []
    for rd in rds:
        m = build_model(cfg, exp["tasks"], exp["pooling"]).to(device)
        m.load_state_dict(torch.load(rd / "model_final.pt", map_location=device, weights_only=True))
        m.eval()
        cal = fold_calibration(rd, cfg, P) if (rd / "predictions.csv").exists() else \
            {"T": 1.0, "thr": 0.5, "conf": None, "H_refer": None}
        members.append({"fold": rd.name, "model": m, "passes": P, **cal})
    if not members:
        raise FileNotFoundError(f"Aucun model_final.pt dans {family}/fold*")
    return members


# ----------------------------------------------------------------------------- prétraitement d'un examen brut
def _stack(paths: dict, spacing):
    t2 = resample_to_spacing(read_image(paths["t2w"]), spacing)
    chans = [sitk.GetArrayFromImage(t2)]
    for s in ("adc", "hbv"):
        chans.append(sitk.GetArrayFromImage(resample_like(read_image(paths[s]), t2)))
    return t2, np.stack(chans).astype(np.float32)


def _crop_norm(img, gland, cfg, spacing):
    margin = np.ceil(np.array(cfg["data"]["crop_margin_mm"])[::-1] / np.array(spacing)[::-1]).astype(int)
    sl = bbox_with_margin(gland, margin, gland.shape)
    x = img[(slice(None),) + sl].copy()
    g = gland[sl]
    for c in range(x.shape[0]):
        x[c] = zscore_in_mask(x[c], g)
    return x, g, sl


@torch.no_grad()
def _zones(model, x):
    t = [int(np.ceil(s / d) * d) for s, d in zip(x.shape[1:], TOTAL_STRIDE)]
    z = model(torch.from_numpy(pad_to(x, t))[None].float(), heads=("zone",))["zone"].argmax(1)[0].numpy()
    return unpad(z, x.shape[1:])


def locate_gland(members, img, spacing, cfg, box_mm=(90.0, 90.0, 60.0)) -> tuple[np.ndarray, bool]:
    """Passe 1 : recadrage central (la prostate est au centre du champ en IRM prostatique), zones prédites par
    le décodeur zonal ; vote majoritaire des modèles. Retourne (masque de glande sur la grille rééchantillonnée,
    localisation réussie). En cas d'échec, tout le recadrage central est gardé et l'examen sera RÉFÉRÉ (D-37)."""
    shape = np.array(img.shape[1:])
    half = np.ceil(np.array(box_mm)[::-1] / np.array(spacing)[::-1] / 2).astype(int)
    c = shape // 2
    sl = tuple(slice(max(0, ci - h), min(si, ci + h)) for ci, h, si in zip(c, half, shape))
    x = img[(slice(None),) + sl].copy()
    for k in range(x.shape[0]):
        x[k] = zscore_in_mask(x[k], np.ones(x.shape[1:], bool))
    votes = [(_zones(m["model"], x) > 0) for m in members if m["model"].zone_dec is not None]
    if not votes:
        raise RuntimeError("Le modèle n'a pas de décodeur zonal : fournir --gland")
    g = np.zeros(img.shape[1:], np.uint8)
    g[sl] = (np.mean(votes, 0) >= 0.5).astype(np.uint8)
    ok = bool(g.sum() >= 50)
    if not ok:         # échec de localisation : on garde tout le recadrage central (signalé, examen référé)
        g[sl] = 1
    return g, ok


# ----------------------------------------------------------------------------- prédiction
def predict_exam(members, paths: dict, cfg: dict, passes: int | None = None, gland_path: str | None = None) -> dict:
    """passes = passes MC par modèle ; None = celles utilisées pour calibrer chaque modèle (recommandé)."""
    spacing = cfg["data"]["spacing"]
    t2_orig = read_image(paths["t2w"])
    t2, img = _stack(paths, spacing)
    gland_ok = True
    if gland_path:
        gland = (sitk.GetArrayFromImage(resample_like(read_image(gland_path), t2, sitk.sitkNearestNeighbor)) > 0)
        gland, gsrc = gland.astype(np.uint8), "fourni"
    else:
        (gland, gland_ok), gsrc = locate_gland(members, img, spacing, cfg), "prédit (décodeur zonal)"
    gland_ml = float(gland.sum() * np.prod(spacing) / 1000)
    vmin, vmax = cfg.get("deployment", {}).get("gland_volume_ml", [10.0, 300.0])
    gland_warn = []
    if not gland_ok:
        gland_warn.append("localisation de la glande échouée : recadrage central utilisé")
    if not vmin <= gland_ml <= vmax:
        gland_warn.append(f"volume de glande {gland_ml:.0f} mL hors de l'intervalle plausible [{vmin:g}, {vmax:g}] mL")
    x, g, sl = _crop_norm(img, gland, cfg, spacing)
    target = [int(np.ceil(s / d) * d) for s, d in zip(x.shape[1:], TOTAL_STRIDE)]
    xt = torch.from_numpy(pad_to(x, target))[None].float()
    per, prob_sum = [], np.zeros(x.shape[1:], np.float32)
    for m in members:
        lg, seg = U.mc_predict(m["model"], xt, passes or m.get("passes", cfg["uncertainty"]["mc_passes"]))
        prob = unpad(seg[0, 0], x.shape[1:]) if seg is not None else np.zeros(x.shape[1:], np.float32)
        prob_sum += prob / len(members)
        if lg is not None:
            s = U.summarize_passes(np.atleast_2d(lg), m["T"])
            p, H, mi = float(s["p"][0]), float(s["entropy"][0]), float(s["mi"][0])
        else:
            p, H, mi = float(prob.max()), float("nan"), float("nan")
        r = {"fold": m["fold"], "p": p, "entropy": H, "mi": mi, "positive": p >= m["thr"]}
        if m["conf"]:
            st = U.prediction_sets(np.array([p]), m["conf"])[0]
            r["conformal_set"] = [int(c) for c in (0, 1) if st[c]]
        r["refer"] = bool((m["conf"] and len(r.get("conformal_set", [0, 1])) != 1)
                          or (m["H_refer"] is not None and H == H and H > m["H_refer"]))
        per.append(r)
    p_ens = float(np.mean([r["p"] for r in per]))
    reasons = []
    if sum(r["refer"] for r in per) > len(per) / 2:
        reasons.append("incertitude (ensemble conforme non singleton ou entropie > seuil) pour la majorité des modèles")
    if gland_warn and gsrc != "fourni":     # glande prédite peu fiable → la prédiction l'est aussi
        reasons += gland_warn
    refer = bool(reasons)
    positive = sum(r["positive"] for r in per) > len(per) / 2
    full = np.zeros(img.shape[1:], np.float32)
    full[sl] = prob_sum
    pm = sitk.GetImageFromArray(full); pm.CopyInformation(t2)
    pm_orig = resample_like(pm, t2_orig, sitk.sitkLinear)
    adc = img[1][gland > 0]
    return {"p_cspca": p_ens, "entropy": float(U.bin_entropy(np.array([p_ens]))[0]),
            "decision": "RÉFÉRER" if refer else ("POSITIF" if positive else "NÉGATIF"),
            "refer_reasons": reasons, "per_model": per, "gland_source": gsrc, "gland_localization_ok": gland_ok,
            "gland_warnings": gland_warn, "gland_volume_ml": gland_ml,
            "lesion_max_prob": float(prob_sum.max()),
            "lesion_volume_ml_p50": float((prob_sum >= 0.5).sum() * np.prod(spacing) / 1000),
            # espacements lus dans l'en-tête D'ORIGINE (la T2W rééchantillonnée vaut toujours 0,5 mm — D-37)
            "features": {"spacing_x": t2_orig.GetSpacing()[0], "spacing_z": t2_orig.GetSpacing()[2],
                         "adc_median_gland": float(np.median(adc)) if adc.size else float("nan"),
                         "adc_p10_gland": float(np.percentile(adc, 10)) if adc.size else float("nan"),
                         "gland_volume_ml": gland_ml,
                         "p_cspca": p_ens, "entropy": float(np.nanmean([r["entropy"] for r in per]))},
            "_prob_map": pm_orig}


def find_sequences(folder: Path) -> dict:
    """Repère T2W/ADC/HBV dans un dossier (conventions PI-CAI *_t2w.mha, Prostate158 t2.nii.gz, ou noms libres)."""
    keys = {"t2w": ("_t2w", "t2."), "adc": ("_adc", "adc."), "hbv": ("_hbv", "dwi.", "_dwi", "hbv.")}
    found = {}
    for f in sorted(Path(folder).iterdir()):
        n = f.name.lower()
        for k, pats in keys.items():
            if k not in found and any(p in n for p in pats) and n.endswith((".mha", ".nii.gz", ".nii", ".mhd", ".nrrd")):
                found[k] = str(f)
    missing = set(keys) - set(found)
    if missing:
        raise FileNotFoundError(f"{folder} : séquences manquantes {sorted(missing)}")
    return found
