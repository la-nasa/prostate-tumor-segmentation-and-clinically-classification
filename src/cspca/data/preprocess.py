"""Prétraitement (rapport §3.5).

Étapes, dans l'ordre, pour un examen :
1. Lecture T2W, ADC, HBV (.mha) — SimpleITK conserve la géométrie physique (origine, espacement, direction).
2. Contrôle des en-têtes : distance entre les centres physiques des séquences (alerte si > seuil).
3. Rééchantillonnage de la T2W à 0.5 x 0.5 x 3.0 mm (B-spline) ; ADC et HBV sont rééchantillonnées
   SUR LA GRILLE de la T2W rééchantillonnée => alignement par coordonnées physiques (= recalage
   rigide implicite donné par les en-têtes). Un recalage rigide optionnel (information mutuelle)
   est disponible si le contrôle visuel de 5 % des cas révèle un décalage.
4. Masques (lésion, glande, zones) : même grille, interpolation au PLUS PROCHE VOISIN (jamais linéaire :
   on ne doit pas créer de labels intermédiaires).
5. Recadrage autour du masque de glande IA + marge.
6. Normalisation z-score PAR SÉQUENCE, statistiques calculées DANS la glande.
Sortie : .npz avec image float16 (3, Z, Y, X), lesion uint8, zones uint8, gland uint8, meta.
Convention d'axes interne : (Z, Y, X) = ordre NumPy de SimpleITK.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .labels import cspca_binary


def read_image(path: str) -> sitk.Image:
    return sitk.ReadImage(str(path))


def header_offset_mm(a: sitk.Image, b: sitk.Image) -> float:
    """Distance (mm) entre les centres physiques de deux images."""
    def center(img):
        idx = [(s - 1) / 2.0 for s in img.GetSize()]
        return np.array(img.TransformContinuousIndexToPhysicalPoint(idx))
    return float(np.linalg.norm(center(a) - center(b)))


def resample_to_spacing(img: sitk.Image, spacing, interp=sitk.sitkBSpline) -> sitk.Image:
    spacing = [float(s) for s in spacing]
    size = [int(round(sz * sp / ns)) for sz, sp, ns in zip(img.GetSize(), img.GetSpacing(), spacing)]
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(spacing)
    f.SetSize([max(1, s) for s in size])
    f.SetOutputDirection(img.GetDirection())
    f.SetOutputOrigin(img.GetOrigin())
    f.SetInterpolator(interp)
    f.SetDefaultPixelValue(0)
    return f.Execute(img)


def resample_like(img: sitk.Image, ref: sitk.Image, interp=sitk.sitkBSpline, transform=None) -> sitk.Image:
    return sitk.Resample(img, ref, transform or sitk.Transform(), interp, 0.0, img.GetPixelID())


def rigid_register(fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform:
    """Recalage rigide optionnel (Euler 3D, information mutuelle de Mattes)."""
    fixed_f = sitk.Cast(fixed, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving, sitk.sitkFloat32)
    init = sitk.CenteredTransformInitializer(fixed_f, moving_f, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.1, seed=0)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 100)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(init, inPlace=False)
    reg.SetInterpolator(sitk.sitkLinear)
    return reg.Execute(fixed_f, moving_f)


def bbox_with_margin(mask: np.ndarray, margin_vox, shape) -> tuple[slice, ...]:
    nz = np.argwhere(mask > 0)
    if len(nz) == 0:  # pas de glande : on garde tout le volume
        return tuple(slice(0, s) for s in shape)
    lo = np.maximum(nz.min(0) - margin_vox, 0)
    hi = np.minimum(nz.max(0) + 1 + margin_vox, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def zscore_in_mask(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask > 0] if mask.sum() > 10 else x.ravel()
    mu, sd = float(vals.mean()), float(vals.std())
    return (x - mu) / (sd if sd > 1e-6 else 1.0)


def preprocess_case(row: dict, cfg: dict, register: bool = False, zones_path: str | None = None,
                    zone_map: dict | None = None, lesion_paths: list | None = None) -> dict:
    """Prétraite un examen ; `row` vient de cases.csv. Retourne un dict prêt pour np.savez.

    zone_map : recodage des labels zonaux d'une source externe vers la convention du projet
               (1 = PZ, 2 = TZ, comme Yuan23) ; lesion_paths : plusieurs masques dont on prend l'union
               (Prostate158 : lecteur 1 sur T2 et sur ADC).
    """
    spacing = cfg["data"]["spacing"]  # (x, y, z) en mm, convention SimpleITK
    t2 = resample_to_spacing(read_image(row["path_t2w"]), spacing)
    meta = {"case_id": row["case_id"], "spacing_xyz": list(spacing)}
    chans = [sitk.GetArrayFromImage(t2).astype(np.float32)]
    for seq in ("adc", "hbv"):
        img = read_image(row[f"path_{seq}"])
        meta[f"header_offset_{seq}_mm"] = header_offset_mm(img, t2)
        tr = rigid_register(t2, img) if register else None
        chans.append(sitk.GetArrayFromImage(resample_like(img, t2, sitk.sitkBSpline, tr)).astype(np.float32))
    img = np.stack(chans)

    def load_mask(path):
        if path is None or (isinstance(path, float) and np.isnan(path)):
            return None
        m = resample_like(read_image(path), t2, sitk.sitkNearestNeighbor)
        return sitk.GetArrayFromImage(m)

    gland = load_mask(row.get("path_gland"))
    if gland is None:
        gland = np.ones(img.shape[1:], np.uint8)
    gland = (gland > 0).astype(np.uint8)
    lesion = np.zeros(img.shape[1:], np.uint8)
    for lp in (lesion_paths or [row.get("path_lesion")]):
        raw_les = load_mask(lp)
        if raw_les is not None:
            lesion |= cspca_binary(raw_les, row["mask_source"], cfg["labels"])
    zones = load_mask(zones_path or row.get("path_zones_ai"))
    if zones is not None and zone_map:
        z2 = np.zeros_like(zones)
        for src, dst in zone_map.items():
            z2[zones == int(src)] = int(dst)
        zones = z2
    zones = np.zeros(img.shape[1:], np.uint8) if zones is None else np.clip(zones, 0, 2).astype(np.uint8)

    margin_zyx = np.ceil(np.array(cfg["data"]["crop_margin_mm"])[::-1] / np.array(spacing)[::-1]).astype(int)
    sl = bbox_with_margin(gland, margin_zyx, gland.shape)
    img, gland, lesion, zones = img[(slice(None),) + sl], gland[sl], lesion[sl], zones[sl]
    for c in range(img.shape[0]):
        img[c] = zscore_in_mask(img[c], gland)
    meta["crop_zyx"] = [[s.start, s.stop] for s in sl]
    meta["shape_zyx"] = list(img.shape[1:])
    return {"image": img.astype(np.float16), "lesion": lesion.astype(np.uint8),
            "zones": zones, "gland": gland, "meta": meta}


def save_case(out: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, image=out["image"], lesion=out["lesion"], zones=out["zones"],
             gland=out["gland"], meta=np.array(str(out["meta"])))


def load_case(path: str | Path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in ("image", "lesion", "zones", "gland")}
