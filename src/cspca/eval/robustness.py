"""Analyse de robustesse R1 (Annexe D) : perturbations simulées, appliquées UNE à la fois, à l'inférence.

1. Bruit ricien à 3 niveaux (le bruit IRM en magnitude est ricien, pas gaussien) ;
2. coupes rééchantillonnées à 4 et 5 mm puis ramenées à 3 mm (protocoles plus épais) ;
3. champ de biais d'intensité lisse (inhomogénéité B1/antennes) ;
4. canal b élevé mis à zéro (mesure la DÉPENDANCE au canal, pas un protocole sans DWI).
Entrée/sortie : tableau (C, Z, Y, X) normalisé ; canaux [T2W, ADC, HBV].
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def rician_noise(x, level, rng):
    sd = level * x.std(axis=(1, 2, 3), keepdims=True)
    shift = x - x.min(axis=(1, 2, 3), keepdims=True)   # magnitude positive
    noisy = np.sqrt((shift + rng.normal(0, 1, x.shape) * sd) ** 2 + (rng.normal(0, 1, x.shape) * sd) ** 2)
    return noisy + x.min(axis=(1, 2, 3), keepdims=True)


def thick_slices(x, new_mm, cur_mm=3.0):
    f = cur_mm / new_mm
    small = ndimage.zoom(x, (1, f, 1, 1), order=1)
    back = ndimage.zoom(small, (1, x.shape[1] / small.shape[1], 1, 1), order=1)
    out = np.zeros_like(x)
    z = min(x.shape[1], back.shape[1])
    out[:, :z] = back[:, :z]
    return out


def bias_field(x, strength, rng):
    z, y, w = x.shape[1:]
    coarse = rng.normal(0, 1, (2, 4, 4))
    field = ndimage.zoom(coarse, (z / 2, y / 4, w / 4), order=3)[:z, :y, :w]
    field = np.exp(strength * field / (np.abs(field).max() + 1e-6))
    return x * field[None]


def perturbations(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "rician_low": lambda x: rician_noise(x, 0.05, rng),
        "rician_mid": lambda x: rician_noise(x, 0.10, rng),
        "rician_high": lambda x: rician_noise(x, 0.20, rng),
        "slices_4mm": lambda x: thick_slices(x, 4.0),
        "slices_5mm": lambda x: thick_slices(x, 5.0),
        "bias_field": lambda x: bias_field(x, 0.3, rng),
        "zero_hbv": lambda x: np.concatenate([x[:2], np.zeros_like(x[2:3])], 0),
    }
