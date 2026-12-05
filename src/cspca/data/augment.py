"""Augmentations 3D sur GPU/CPU, par lot (rapport §3.5).

Principe clé pour le mean teacher : la transformation SPATIALE est tirée une seule fois et appliquée
identiquement aux images et aux masques ; on applique ensuite une augmentation d'INTENSITÉ faible
(vue du professeur) et une forte (vue de l'élève). Les deux vues restent donc alignées voxel à voxel,
condition nécessaire pour comparer p_s(x) et p̄_t(x) dans la perte de cohérence (éq. 3.2).

Choix et justification :
- rotation uniquement dans le plan axial (voxels 6x plus longs en z : une rotation hors plan
  interpolerait entre coupes distantes de 3 mm) ;
- miroir uniquement gauche-droite (les autres retournements sont anatomiquement impossibles) ;
- masques : interpolation au plus proche voisin.
Tenseurs : (B, C, Z, Y, X). Dans affine_grid, les coordonnées sont ordonnées (x, y, z).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _rand(b, lo, hi, device):
    return torch.empty(b, device=device).uniform_(lo, hi)


def sample_spatial(b: int, shape_zyx, device, p_rot=0.2, max_rot_deg=30.0, p_scale=0.2,
                   scale=(0.7, 1.4), p_flip=0.5, p_elastic=0.2, elastic_mag=0.03) -> dict:
    ang = torch.where(torch.rand(b, device=device) < p_rot,
                      _rand(b, -max_rot_deg, max_rot_deg, device) * math.pi / 180, torch.zeros(b, device=device))
    sc = torch.where(torch.rand(b, device=device) < p_scale, _rand(b, *scale, device), torch.ones(b, device=device))
    flip = torch.rand(b, device=device) < p_flip
    el = torch.rand(b, device=device) < p_elastic
    disp = torch.randn(b, 2, 4, 6, 6, device=device) * elastic_mag * el.view(b, 1, 1, 1, 1)
    return {"angle": ang, "scale": sc, "flip": flip, "disp": disp, "shape": tuple(shape_zyx)}


def _grid(params: dict, device) -> torch.Tensor:
    z, y, x = params["shape"]
    b = params["angle"].shape[0]
    cos, sin, s = torch.cos(params["angle"]), torch.sin(params["angle"]), params["scale"]
    # Correction du rapport d'aspect pour une vraie rotation physique dans le plan (X et Y ont le même espacement).
    ax = x / max(x, y)
    ay = y / max(x, y)
    theta = torch.zeros(b, 3, 4, device=device)
    theta[:, 0, 0] = cos / s
    theta[:, 0, 1] = -sin / s * ay / ax
    theta[:, 1, 0] = sin / s * ax / ay
    theta[:, 1, 1] = cos / s
    theta[:, 2, 2] = 1.0
    flip = torch.where(params["flip"], -1.0, 1.0)
    theta[:, 0, :] = theta[:, 0, :] * flip.view(b, 1)
    grid = F.affine_grid(theta, (b, 1, z, y, x), align_corners=False)
    disp = F.interpolate(params["disp"], size=(z, y, x), mode="trilinear", align_corners=False)
    grid = grid.clone()
    grid[..., 0] = grid[..., 0] + disp[:, 0]
    grid[..., 1] = grid[..., 1] + disp[:, 1]
    return grid


def apply_spatial(img: torch.Tensor, params: dict, masks: list[torch.Tensor] | None = None):
    grid = _grid(params, img.device)
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    outm = []
    for m in masks or []:
        mm = F.grid_sample(m.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
        outm.append(mm.round().to(m.dtype))
    return out, outm


def intensity(img: torch.Tensor, strong: bool) -> torch.Tensor:
    """Augmentation d'intensité : faible (professeur) ou forte (élève)."""
    b, c = img.shape[:2]
    dev = img.device
    x = img
    p = 0.8 if strong else 0.15
    # bruit gaussien
    sd = torch.where(torch.rand(b, 1, 1, 1, 1, device=dev) < p,
                     _rand(b, 0.0, 0.1 if strong else 0.03, dev).view(b, 1, 1, 1, 1), torch.zeros(b, 1, 1, 1, 1, device=dev))
    x = x + torch.randn_like(x) * sd
    # contraste multiplicatif par canal
    if strong:
        mul = torch.where(torch.rand(b, c, 1, 1, 1, device=dev) < 0.5,
                          _rand(b * c, 0.75, 1.25, dev).view(b, c, 1, 1, 1), torch.ones(b, c, 1, 1, 1, device=dev))
        mean = x.mean(dim=(2, 3, 4), keepdim=True)
        x = (x - mean) * mul + mean
    # gamma (sur intensités ramenées à [0,1] puis restaurées)
    g = torch.where(torch.rand(b, 1, 1, 1, 1, device=dev) < (0.5 if strong else 0.1),
                    _rand(b, 0.7, 1.5, dev).view(b, 1, 1, 1, 1), torch.ones(b, 1, 1, 1, 1, device=dev))
    mn = x.amin(dim=(2, 3, 4), keepdim=True)
    mx = x.amax(dim=(2, 3, 4), keepdim=True)
    rng = (mx - mn).clamp_min(1e-6)
    x = ((x - mn) / rng).clamp(0, 1) ** g * rng + mn
    # basse résolution simulée (dans le plan)
    if strong and torch.rand(1).item() < 0.25:
        z, y, w = x.shape[2:]
        f = float(_rand(1, 1.0, 2.0, dev))
        small = F.interpolate(x, size=(z, max(4, int(y / f)), max(4, int(w / f))), mode="trilinear", align_corners=False)
        x = F.interpolate(small, size=(z, y, w), mode="trilinear", align_corners=False)
    return x
