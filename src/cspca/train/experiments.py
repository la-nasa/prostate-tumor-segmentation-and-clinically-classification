"""Registre des configurations (rapport Table 3.3).

B1 (nnU-Net) est entraîné avec l'outil officiel nnU-Net v2 : voir scripts/export_nnunet.py.
Chaque entrée décrit : tâches, initialisation SSL, semi-supervision, pooling, pondération, filtre.
"""
from __future__ import annotations

BASE = dict(tasks=("seg", "cls", "zone"), ssl=True, semi=True, pooling="gated",
            learned_weights=True, fixed_weights=(1.0, 1.0), entropy_filter=True,
            cls_labels_restricted=False)

EXPERIMENTS: dict[str, dict] = {
    "P":   {},                                                   # cadre proposé (H1–H3)
    "B2":  dict(tasks=("cls",), semi=False),                     # classifieur mono-tâche, même encodeur SSL
    "B1p": dict(tasks=("seg",), ssl=False, semi=False),          # substitut de nnU-Net (pilote CPU, D-29)
    "B3":  dict(ssl=False, semi=False),                          # multitâche seul
    "B4":  dict(tasks=("seg",), semi=False),                     # segmentation mono-tâche + SSL
    "A1":  dict(ssl=False),                                      # P sans pré-entraînement
    "A2":  dict(semi=False),                                     # P sans perte de cohérence
    "A3a": dict(learned_weights=False, fixed_weights=(1.0, 1.0)),
    "A3b": dict(learned_weights=False, fixed_weights=(1.0, 0.5)),
    "A3c": dict(learned_weights=False, fixed_weights=(0.5, 1.0)),
    "A4":  dict(tasks=("seg", "cls")),                           # sans décodeur zonal
    "A5":  dict(entropy_filter=False),                           # sans filtre d'entropie
    "A6":  dict(pooling="global"),                               # pooling global seul
    "A7":  dict(pooling="nogate"),                               # sans gate γ
    "S2":  dict(cls_labels_restricted=True),                     # labels d'examen aussi limités à f
}


def get_experiment(name: str) -> dict:
    if name not in EXPERIMENTS:
        raise KeyError(f"Configuration inconnue {name}. Choix : {sorted(EXPERIMENTS)} (B1 = nnU-Net externe)")
    e = dict(BASE)
    e.update(EXPERIMENTS[name])
    e["name"] = name
    return e
