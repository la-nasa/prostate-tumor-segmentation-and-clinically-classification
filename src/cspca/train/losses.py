"""Fonctions de perte (rapport §3.7.2, éq. 3.1 et 3.2).

- L_seg  = Dice souple + focale (γ=2) : le Dice compense le déséquilibre lésion/fond à l'échelle du
  volume ; la focale pondère moins les voxels de fond faciles et est associée à une meilleure calibration.
  La perte est FIXÉE à l'avance (pas de sélection sur des patients de validation qui seraient ensuite test).
- L_cls  = BCE focale sur le logit d'examen.
- L_zone = Dice + entropie croisée (3 classes : fond, PZ, TZ), λ_z = 0.5 (tâche auxiliaire).
- Pondération apprise (Kendall et al.) : L = ½e^{-s_s}L_seg + ½e^{-s_c}L_cls + ½(s_s+s_c),
  s = log σ², initialisés à 0 et bornés à [-2, 2] => poids effectifs ½e^{-s} ∈ [0.07, 3.7].
- Cohérence (mean teacher) : erreur quadratique entre p_s et p̄_t sur les voxels retenus par un
  masque d'entropie calculé SÉPARÉMENT pour les voxels « lésion » (p̄_t>=0.5) et « fond » :
  un seuil unique exclurait la plupart des voxels de lésion, sur lesquels le professeur est le moins sûr.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


def soft_dice_loss(logits, target, eps=1.0):
    """Dice souple binaire calculé sur le lot entier (stable quand certains patchs sont vides)."""
    p = torch.sigmoid(logits.float())
    t = target.float()
    inter = (p * t).sum()
    return 1 - (2 * inter + eps) / (p.sum() + t.sum() + eps)


def focal_bce(logits, target, gamma=2.0):
    logits, target = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean()


def seg_loss(logits, target, gamma=2.0):
    return soft_dice_loss(logits, target) + focal_bce(logits, target, gamma)


def zone_loss(logits, target):
    t = target.squeeze(1).long()
    ce = F.cross_entropy(logits.float(), t)
    p = torch.softmax(logits.float(), 1)
    oh = F.one_hot(t, logits.shape[1]).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    dice = 1 - ((2 * (p * oh).sum(dims) + 1) / (p.sum(dims) + oh.sum(dims) + 1))[1:].mean()
    return ce + dice


class TaskWeighting(nn.Module):
    """Pondération par incertitude homoscédastique apprise, ou fixe (ablation A3)."""

    def __init__(self, learned=True, fixed=(1.0, 1.0), clip=(-2.0, 2.0)):
        super().__init__()
        self.learned, self.fixed, self.clip = learned, fixed, clip
        self.s = nn.Parameter(torch.zeros(2), requires_grad=learned)

    def forward(self, l_seg, l_cls):
        if not self.learned:
            return self.fixed[0] * l_seg + self.fixed[1] * l_cls
        s_s, s_c = self.s[0], self.s[1]
        return 0.5 * torch.exp(-s_s) * l_seg + 0.5 * torch.exp(-s_c) * l_cls + 0.5 * (s_s + s_c)

    @torch.no_grad()
    def clamp_(self):
        self.s.clamp_(*self.clip)


def binary_entropy(p):
    p = p.clamp(EPS, 1 - EPS)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))


def entropy_filter_mask(p_teacher, q_lesion: float, q_background: float):
    """Masque m(x) par volume et par groupe : garde les voxels sous le q-ième percentile d'entropie."""
    H = binary_entropy(p_teacher)
    m = torch.zeros_like(H)
    b = H.shape[0]
    for i in range(b):
        h = H[i].flatten()
        les = (p_teacher[i].flatten() >= 0.5)
        mi = torch.zeros_like(h)
        for grp, q in ((les, q_lesion), (~les, q_background)):
            if grp.sum() == 0:
                continue
            thr = torch.quantile(h[grp].float(), q) if grp.sum() < 2**24 else h[grp].median()
            mi[grp & (h <= thr)] = 1.0
        m[i] = mi.view_as(H[i])
    return m, H


def consistency_loss(p_student, p_teacher, mask):
    """Éq. 3.2 : Σ m ||p_s - p̄_t||² / (Σ m + ε)."""
    return (mask * (p_student - p_teacher) ** 2).sum() / (mask.sum() + EPS)


def excluded_lesion_share(p_teacher, ref_mask, q_lesion, q_background):
    """Part des voxels de lésion de RÉFÉRENCE exclus par le filtre (contrôle sur la validation masquée)."""
    m, _ = entropy_filter_mask(p_teacher, q_lesion, q_background)
    ref = ref_mask.float()
    n = ref.sum()
    return float(((1 - m) * ref).sum() / n) if n > 0 else float("nan")


def rampup(epoch: float, length: int) -> float:
    """Montée sigmoïde classique du mean teacher : exp(-5(1-t)²)."""
    if length <= 0:
        return 1.0
    t = min(max(epoch / length, 0.0), 1.0)
    return float(torch.exp(torch.tensor(-5.0 * (1 - t) ** 2)))
