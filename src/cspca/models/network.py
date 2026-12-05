"""Réseau multitâche 3D (rapport §3.6, Figure 3.1).

Encodeur : U-Net résiduel 3D à 5 niveaux (topologie nnU-Net pour PI-CAI).
- Voxels 0.5 x 0.5 x 3 mm (anisotropie 6) => niveaux 0-1 : noyaux 1x3x3 (Z,Y,X) ;
  sous-échantillonnage d'abord dans le plan seulement : pas (1,2,2),(1,2,2),(2,2,2),(2,2,2).
- Dropout 0.2 après chaque bloc résiduel des 2 niveaux les plus profonds -> MC dropout à l'inférence.
- InstanceNorm (pas de statistiques courantes) : activer le dropout à l'inférence ne change rien d'autre.
Décodeurs : lésion (1 logit/voxel) et zones (fond, PZ, TZ) — auxiliaire.
Tête de classification (pooling gaté) :
  g  = GAP(F)                              (moyenne globale du goulot F)
  w  = softmax_voxels(logits lésion sous-échantillonnés)
  a  = Σ_x w(x) F(x)                        (moyenne pondérée par la lésion)
  γ  = moyenne des 1 % de probabilités les plus élevées (sans gradient)
  a* = γ a + (1-γ) g ;   logit = MLP([g, a*])
Pourquoi le gate γ : un softmax ne dépend que des DIFFÉRENCES de logits ; une carte basse partout
concentrerait quand même w sur quelques voxels. γ≈0 si aucune lésion n'est prédite -> a*≈g.
Ablations : pooling="global" (A6), pooling="nogate" (A7) ; zones=False (A4) ; tasks restreintes (B2, B4).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDES = [(1, 1, 1), (1, 2, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2)]
KERNELS = [(1, 3, 3), (1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)]
TOTAL_STRIDE = (4, 16, 16)


def _pad(k):
    return tuple(x // 2 for x in k)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, kernel, stride, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, kernel, stride, _pad(kernel), bias=False)
        self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.conv2 = nn.Conv3d(cout, cout, kernel, 1, _pad(kernel), bias=False)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.skip = (nn.Identity() if cin == cout and stride == (1, 1, 1)
                     else nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.InstanceNorm3d(cout, affine=True)))
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        y = self.act(self.n1(self.conv1(x)))
        y = self.n2(self.conv2(y))
        return self.drop(self.act(y + self.skip(x)))


class Encoder(nn.Module):
    def __init__(self, in_ch=3, features=(32, 64, 128, 256, 320), dropout=0.2):
        super().__init__()
        self.levels = nn.ModuleList()
        c = in_ch
        n = len(features)
        for i, f in enumerate(features):
            d = dropout if i >= n - 2 else 0.0
            self.levels.append(nn.Sequential(ResBlock(c, f, KERNELS[i], STRIDES[i], d),
                                             ResBlock(f, f, KERNELS[i], (1, 1, 1), d)))
            c = f
        self.features = list(features)

    def forward(self, x):
        feats = []
        for lvl in self.levels:
            x = lvl(x)
            feats.append(x)
        return feats  # [niveau0 (pleine résolution), ..., goulot]


class Decoder(nn.Module):
    def __init__(self, features, out_ch):
        super().__init__()
        self.ups, self.blocks = nn.ModuleList(), nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.ups.append(nn.ConvTranspose3d(features[i], features[i - 1], STRIDES[i], STRIDES[i], bias=False))
            self.blocks.append(ResBlock(2 * features[i - 1], features[i - 1], KERNELS[i - 1], (1, 1, 1)))
        self.head = nn.Conv3d(features[0], out_ch, 1)

    def forward(self, feats):
        x = feats[-1]
        for j, (up, blk) in enumerate(zip(self.ups, self.blocks)):
            skip = feats[-2 - j]
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = blk(torch.cat([x, skip], 1))
        return self.head(x)


class GatedPoolingHead(nn.Module):
    def __init__(self, c, hidden=128, pooling="gated", top_fraction=0.01, dropout=0.2):
        super().__init__()
        assert pooling in ("gated", "nogate", "global")
        self.pooling, self.top = pooling, top_fraction
        cin = c if pooling == "global" else 2 * c
        self.mlp = nn.Sequential(nn.Linear(cin, hidden), nn.LeakyReLU(0.01, inplace=True),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, F_, lesion_logits=None):
        b, c = F_.shape[:2]
        g = F_.mean(dim=(2, 3, 4))
        info = {}
        if self.pooling == "global" or lesion_logits is None:
            return self.mlp(g).squeeze(1), info
        lg = F.adaptive_avg_pool3d(lesion_logits, F_.shape[2:]).flatten(1)       # (B, V)
        w = torch.softmax(lg.float(), dim=1).to(F_.dtype)
        a = torch.einsum("bv,bcv->bc", w, F_.flatten(2))
        if self.pooling == "gated":
            with torch.no_grad():
                p = torch.sigmoid(lg.float())
                k = max(1, int(round(self.top * p.shape[1])))
                gamma = p.topk(k, dim=1).values.mean(1, keepdim=True).to(F_.dtype)
            a = gamma * a + (1 - gamma) * g
            info["gamma"] = gamma.squeeze(1).detach()
        return self.mlp(torch.cat([g, a], 1)).squeeze(1), info


class MultiTaskNet(nn.Module):
    """tasks ⊆ {"seg", "cls", "zone"}. P = toutes ; B2 = {"cls"} ; B4 = {"seg"}."""

    def __init__(self, in_ch=3, features=(32, 64, 128, 256, 320), dropout=0.2, n_zones=2,
                 tasks=("seg", "cls", "zone"), pooling="gated", top_fraction=0.01):
        super().__init__()
        self.tasks = set(tasks)
        self.encoder = Encoder(in_ch, features, dropout)
        self.lesion_dec = Decoder(features, 1) if "seg" in self.tasks else None
        self.zone_dec = Decoder(features, n_zones + 1) if "zone" in self.tasks else None
        if "cls" in self.tasks:
            pool = pooling if "seg" in self.tasks else "global"
            self.cls_head = GatedPoolingHead(features[-1], pooling=pool, top_fraction=top_fraction, dropout=dropout)
        else:
            self.cls_head = None

    def forward(self, x, return_features=False, heads=None):
        """heads : sous-ensemble de {"seg", "cls", "zone"} à calculer (None = toutes).
        Le décodeur zonal est auxiliaire : inutile pendant les passes MC et pour le professeur (gain de temps)."""
        feats = self.encoder(x)
        out = {}
        want = set(heads) if heads is not None else {"seg", "cls", "zone"}
        if self.lesion_dec is not None and ("seg" in want or "cls" in want):
            out["seg"] = self.lesion_dec(feats)       # nécessaire aussi au pooling gaté de la tête cls
        if self.zone_dec is not None and "zone" in want:
            out["zone"] = self.zone_dec(feats)
        if self.cls_head is not None and "cls" in want:
            out["cls"], info = self.cls_head(feats[-1], out.get("seg"))
            out.update(info)
        if return_features:
            out["features"] = feats
        return out


def set_mc_dropout(model: nn.Module, active: bool) -> None:
    """Active (ou non) uniquement les couches Dropout : le reste reste en mode eval."""
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout3d)):
            m.train(active)


def build_model(cfg: dict, tasks=("seg", "cls", "zone"), pooling="gated") -> MultiTaskNet:
    m = cfg["model"]
    return MultiTaskNet(m["in_channels"], tuple(m["features"]), m["dropout"], m["n_zones"],
                        tasks, pooling, m["gate_top_fraction"])
