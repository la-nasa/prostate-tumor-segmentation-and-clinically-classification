"""Pré-entraînement auto-supervisé par reconstruction de volumes masqués (rapport §3.7.1, Annexe D).

- Crops 96 x 96 x 16 (x,y,z) -> (16, 96, 96) en (Z,Y,X) ; blocs 8 x 8 x 2 -> (2, 8, 8).
- 60 % des blocs mis à zéro dans TOUS les canaux (sinon le réseau recopierait l'ADC depuis la T2W).
- Décodeur léger : 3 étages de convolutions transposées + interpolation finale + conv 1x1 ;
  il est JETÉ après le pré-entraînement : seuls les poids de l'encodeur sont transférés.
- Perte L1 calculée UNIQUEMENT sur les voxels masqués (sinon la tâche triviale « recopier les
  voxels visibles » domine).
- Pourquoi pas de contrastif (Swin UNETR) : il faut beaucoup de paires négatives par lot, impossible
  avec des volumes 3D sur un GPU de 16 Go.
- Aucune fuite : par fold, seules les images du sous-ensemble train sont utilisées.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .network import STRIDES, Encoder


def block_mask(shape_bczyx, block_zyx=(2, 8, 8), ratio=0.6, device="cpu") -> torch.Tensor:
    """Masque binaire (B,1,Z,Y,X) : 1 = voxel caché."""
    b, _, z, y, x = shape_bczyx
    gz, gy, gx = [max(1, -(-s // k)) for s, k in zip((z, y, x), block_zyx)]
    n = gz * gy * gx
    k = int(round(ratio * n))
    scores = torch.rand(b, n, device=device)
    idx = scores.argsort(1)[:, :k]
    m = torch.zeros(b, n, device=device)
    m.scatter_(1, idx, 1.0)
    m = m.view(b, 1, gz, gy, gx)
    m = m.repeat_interleave(block_zyx[0], 2).repeat_interleave(block_zyx[1], 3).repeat_interleave(block_zyx[2], 4)
    return m[:, :, :z, :y, :x]


class MaskedReconstruction(nn.Module):
    def __init__(self, encoder: Encoder, out_ch=3):
        super().__init__()
        self.encoder = encoder
        f = encoder.features
        ups, c_in = [], f[4]
        for i, c_out in zip((4, 3, 2), (f[3], f[2], f[1])):
            ups += [nn.ConvTranspose3d(c_in, c_out, STRIDES[i], STRIDES[i]),
                    nn.InstanceNorm3d(c_out, affine=True), nn.LeakyReLU(0.01, inplace=True)]
            c_in = c_out
        self.decoder = nn.Sequential(*ups)
        self.head = nn.Conv3d(f[1], out_ch, 1)

    def forward(self, x, mask):
        feats = self.encoder(x * (1 - mask))
        y = self.decoder(feats[-1])
        y = F.interpolate(y, size=x.shape[2:], mode="trilinear", align_corners=False)
        return self.head(y)


def masked_l1(pred, target, mask):
    m = mask.expand_as(target)
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp_min(1.0)
