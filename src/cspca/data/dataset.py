"""Jeux de données PyTorch : échantillonnage de patchs à partir des .npz prétraités.

- Patch (Z, Y, X) = (20, 160, 160) par défaut (config en x,y,z inversée ici).
- Sur-échantillonnage de l'avant-plan (comme nnU-Net) : pour un examen masqué positif, avec une
  probabilité p_fg le patch est centré sur un voxel de lésion ; sinon centre aléatoire.
  Pourquoi : à 5 % de masques il n'y a que ~14 positifs masqués par fold ; sans sur-échantillonnage
  la plupart des patchs ne contiendraient aucune lésion.
- Les volumes plus petits que le patch sont complétés par des zéros (= moyenne après z-score).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import load_case


def pad_to(arr: np.ndarray, shape, value=0) -> np.ndarray:
    sp = arr.shape[-3:]
    pads = [(0, 0)] * (arr.ndim - 3) + [((max(0, t - s)) // 2, max(0, t - s) - (max(0, t - s)) // 2)
                                         for s, t in zip(sp, shape)]
    return np.pad(arr, pads, constant_values=value) if any(p != (0, 0) for p in pads) else arr


def crop_patch(case: dict, patch_zyx, rng: np.random.Generator, p_fg: float) -> dict:
    img = pad_to(case["image"], patch_zyx)
    les = pad_to(case["lesion"], patch_zyx)
    zon = pad_to(case["zones"], patch_zyx)
    shape = np.array(img.shape[1:])
    ps = np.array(patch_zyx)
    fg = np.argwhere(les > 0) if (case.get("has_mask", False) and rng.random() < p_fg) else None
    if fg is not None and len(fg):
        c = fg[rng.integers(len(fg))]
        lo = np.clip(c - ps // 2, 0, shape - ps)
    else:
        lo = np.array([rng.integers(0, s - p + 1) for s, p in zip(shape, ps)])
    sl = tuple(slice(int(a), int(a + p)) for a, p in zip(lo, ps))
    return {"image": img[(slice(None),) + sl].astype(np.float32), "lesion": les[sl], "zones": zon[sl]}


class PatchDataset(Dataset):
    """Échantillonne `length` patchs à partir d'un pool d'examens.

    items : liste de dicts {case_id, path, cspca, has_mask}.
    """

    def __init__(self, items: list[dict], patch_zyx, length: int, p_fg: float = 0.33, seed: int = 0,
                 cache: bool = False):
        if not items:
            raise ValueError("pool d'examens vide : fraction trop petite pour ce dataset (aucun examen masqué)")
        self.items, self.patch, self.length, self.p_fg = items, tuple(patch_zyx), length, p_fg
        self.seed, self.cache, self._mem = seed, cache, {}

    def __len__(self):
        return self.length

    def _load(self, it):
        if self.cache and it["case_id"] in self._mem:
            return self._mem[it["case_id"]]
        c = load_case(it["path"])
        if self.cache:
            self._mem[it["case_id"]] = c
        return c

    def __getitem__(self, i):
        rng = np.random.default_rng([*np.atleast_1d(self.seed).tolist(), i])
        it = self.items[rng.integers(len(self.items))]
        case = dict(self._load(it))
        case["has_mask"] = it["has_mask"]
        p = crop_patch(case, self.patch, rng, self.p_fg if it["has_mask"] else 0.0)
        return {
            "image": torch.from_numpy(p["image"]),
            "lesion": torch.from_numpy(p["lesion"].astype(np.int64))[None],
            "zones": torch.from_numpy(p["zones"].astype(np.int64))[None],
            "cspca": torch.tensor(float(it["cspca"])),
            "has_mask": torch.tensor(bool(it["has_mask"])),
            "case_id": it["case_id"],
        }


def full_volume(path: str | Path, divisor=(4, 16, 16)) -> tuple[torch.Tensor, dict, tuple]:
    """Charge un volume entier, complété à des dimensions divisibles par le pas total du réseau."""
    c = load_case(path)
    shape = c["image"].shape[1:]
    target = [int(np.ceil(s / d) * d) for s, d in zip(shape, divisor)]
    img = pad_to(c["image"], target).astype(np.float32)
    return torch.from_numpy(img)[None], c, tuple(shape)


def unpad(arr: np.ndarray, shape) -> np.ndarray:
    """Inverse de pad_to (même convention de centrage)."""
    sl = []
    for s, t in zip(arr.shape[-3:], shape):
        a = (s - t) // 2
        sl.append(slice(a, a + t))
    return arr[(Ellipsis,) + tuple(sl)]
