"""Découverte des fichiers PI-CAI, règle csPCa des masques, examens index et vérifications.

POURQUOI ce module est critique (rapport §3.2) :
- Deux sources de masques experts coexistent au commit ce4a472 des picai_labels :
  * « original » (RUMC/UMCG, 1 295 cas) : labels granulaires (ISUP<=1 -> 1, ISUP 2..5 -> 2..5) ;
  * « Pooch25 » (205 cas positifs) : labels binaires (1 = ISUP>=2).
  Une règle unique « label >= 2 » effacerait toutes les lésions Pooch25.
- L'unité de prédiction est l'examen ; l'unité de test est le patient (1 examen index = le plus ancien).
- Le sous-ensemble « vérifié histologiquement » exclut les négatifs sans prélèvement (IRM seule).
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CASE_RE = re.compile(r"^(\d{5})_(\d{7})")
SEQ_RE = re.compile(r"^(\d{5})_(\d{7})_(t2w|adc|hbv|cor|sag)\.mha$", re.IGNORECASE)


@dataclass
class Inventory:
    """Résultat d'un parcours unique du dossier dataset."""
    root: str
    images: dict = field(default_factory=lambda: defaultdict(dict))  # case -> {seq: path}
    masks: dict = field(default_factory=lambda: defaultdict(dict))   # category -> {case: path}
    marksheets: list = field(default_factory=list)
    other_files: int = 0

    def summary(self) -> dict:
        seq_counts = defaultdict(int)
        for seqs in self.images.values():
            for s in seqs:
                seq_counts[s] += 1
        return {
            "root": self.root,
            "n_cases_with_images": len(self.images),
            "sequence_counts": dict(seq_counts),
            "n_complete_bpmri": sum(all(s in v for s in ("t2w", "adc", "hbv")) for v in self.images.values()),
            "mask_categories": {k: len(v) for k, v in self.masks.items()},
            "marksheets": self.marksheets,
            "other_files": self.other_files,
        }


#: Dossiers retenus au commit ce4a472 (vérifiés sur le dépôt réel, voir DECISIONS D-25).
#: - masques experts « original » : on lit `resampled/` (mêmes annotations, rééchantillonnées sur la grille
#:   T2W) plutôt que `original/` (créées parfois sur la grille ADC/HBV) ;
#: - glande IA : Guerbet23 (le dépôt fournit aussi Bosma22b) ; zones IA : Yuan23 (aussi HeviAI23).
MASK_SOURCES = {
    "lesion_original": ("human_expert", "resampled"),
    "lesion_original_raw": ("human_expert", "original"),
    "lesion_pooch25": ("human_expert", "pooch25"),
    "lesion_ai": ("ai", "bosma22a"),
    "gland_ai": ("whole_gland", "guerbet23"),
    "gland_ai_alt": ("whole_gland", "bosma22b"),
    "zones_ai": ("zonal_pz_tz", "yuan23"),
    "zones_ai_alt": ("zonal_pz_tz", "heviai23"),
}


def classify_mask_path(parts: list[str]) -> str | None:
    """Catégorise un masque d'après les noms EXACTS des dossiers du dépôt picai_labels.

    Pourquoi des noms exacts : le dépôt contient pour une même cible plusieurs dossiers (original/resampled,
    deux algorithmes de glande, deux de zones). Une règle par mots-clés mélangeait ces sources
    (le dernier fichier lu gagnait). On exige donc le dossier feuille exact ET un dossier ancêtre attendu.
    """
    low = [p.lower() for p in parts]
    if not low:
        return None
    for cat, (ancestor, leaf) in MASK_SOURCES.items():
        if low[-1] == leaf and ancestor in low[:-1]:
            return cat
    return None


def scan_dataset(root: str | os.PathLike) -> Inventory:
    """Parcourt le dataset une seule fois (lecture seule)."""
    root = str(root)
    inv = Inventory(root=root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dossier dataset introuvable : {root}")
    for dirpath, _dirs, files in os.walk(root):
        rel_parts = Path(dirpath).relative_to(root).parts
        for fn in files:
            full = os.path.join(dirpath, fn)
            m = SEQ_RE.match(fn)
            if m:
                inv.images[f"{m.group(1)}_{m.group(2)}"][m.group(3).lower()] = full
                continue
            if fn.lower() == "marksheet.csv":
                inv.marksheets.append(full)
                continue
            if fn.endswith((".nii.gz", ".nii", ".mha")):
                cm = CASE_RE.match(fn)
                cat = classify_mask_path(list(rel_parts))
                if cm and cat:
                    inv.masks[cat][f"{cm.group(1)}_{cm.group(2)}"] = full
                    continue
            inv.other_files += 1
    return inv


# ----------------------------------------------------------------------------- marksheet

def load_marksheet(path: str | os.PathLike) -> pd.DataFrame:
    """Charge clinical_information/marksheet.csv et normalise les colonnes utiles."""
    df = pd.read_csv(path, dtype={"patient_id": str, "study_id": str})
    df["patient_id"] = df["patient_id"].str.zfill(5)
    df["study_id"] = df["study_id"].str.zfill(7)
    df["case_id"] = df["patient_id"] + "_" + df["study_id"]
    df["cspca"] = df["case_csPCa"].astype(str).str.upper().eq("YES").astype(int)
    df["mri_date"] = pd.to_datetime(df.get("mri_date"), errors="coerce")
    hp = df.get("histopath_type")
    if hp is None:
        hp = pd.Series([np.nan] * len(df))
    hp = hp.astype("string").str.strip()
    df["has_histology"] = hp.notna() & hp.ne("") & hp.str.upper().ne("NAN")
    # Positifs : toujours prouvés par histopathologie ; négatifs : seulement s'il y a eu prélèvement.
    df["histology_verified"] = (df["cspca"].eq(1) | df["has_histology"]).astype(int)
    if "center" not in df.columns:
        df["center"] = "UNKNOWN"
    return df


def add_index_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Examen index = le plus ancien par patient (dates IRM anonymisées), ex aequo -> study_id.

    Ajoute aussi `alt_index` : pour les patients avec un 1er examen négatif et un examen
    ultérieur positif, l'analyse de sensibilité les indexe sur l'examen positif.
    """
    df = df.copy()
    order = df.sort_values(["patient_id", "mri_date", "study_id"], na_position="last")
    first = order.groupby("patient_id").head(1).index
    df["is_index"] = 0
    df.loc[first, "is_index"] = 1
    df["alt_index"] = df["is_index"]
    for pid, g in df.groupby("patient_id"):
        if len(g) > 1 and g.loc[g.is_index == 1, "cspca"].iloc[0] == 0 and g["cspca"].max() == 1:
            pos = g[g.cspca == 1].sort_values(["mri_date", "study_id"]).index[0]
            df.loc[g.index, "alt_index"] = 0
            df.loc[pos, "alt_index"] = 1
    return df


# ----------------------------------------------------------------------------- règle csPCa

def cspca_binary(mask: np.ndarray, source: str, cfg_labels: dict | None = None) -> np.ndarray:
    """Convertit un masque de lésion brut en masque binaire csPCa.

    original : csPCa si label >= 2 ; Pooch25 : csPCa si label == 1 (rapport §3.2, Table B.1).
    """
    cfg_labels = cfg_labels or {"original_cspca_min_label": 2, "pooch25_cspca_label": 1}
    if source == "original":
        return (mask >= cfg_labels["original_cspca_min_label"]).astype(np.uint8)
    if source == "pooch25":
        return (mask == cfg_labels["pooch25_cspca_label"]).astype(np.uint8)
    if source == "binary":   # données externes (Prostate158) : tout voxel annoté = lésion
        return (mask > 0).astype(np.uint8)
    raise ValueError(f"source de masque inconnue : {source}")


def attach_paths(df: pd.DataFrame, inv: Inventory) -> pd.DataFrame:
    """Ajoute à chaque examen ses chemins d'images et de masques et la source de masque."""
    df = df.copy()
    for seq in ("t2w", "adc", "hbv"):
        df[f"path_{seq}"] = df["case_id"].map(lambda c, s=seq: inv.images.get(c, {}).get(s))
    orig = inv.masks.get("lesion_original", {})
    pooch = inv.masks.get("lesion_pooch25", {})
    src, path = [], []
    for c in df["case_id"]:
        if c in pooch:          # Pooch25 prioritaire : au commit ce4a472 il remplace le masque IA
            src.append("pooch25"); path.append(pooch[c])
        elif c in orig:
            src.append("original"); path.append(orig[c])
        else:
            src.append(None); path.append(None)
    df["mask_source"] = src
    df["path_lesion"] = path
    df["path_gland"] = df["case_id"].map(inv.masks.get("gland_ai", {}).get)
    df["path_zones_ai"] = df["case_id"].map(inv.masks.get("zones_ai", {}).get)
    df["both_sources"] = df["case_id"].map(lambda c: int(c in orig and c in pooch))
    return df


def verify_masks(df: pd.DataFrame, reader) -> pd.DataFrame:
    """Vérifie que chaque positif contient des voxels csPCa et chaque négatif aucun.

    `reader(path) -> np.ndarray`. Retourne une table des incohérences (vide = OK).
    """
    issues = []
    for row in df.itertuples():
        if row.path_lesion is None:
            issues.append((row.case_id, "masque manquant", row.cspca, None))
            continue
        n = int(cspca_binary(reader(row.path_lesion), row.mask_source).sum())
        if row.cspca == 1 and n == 0:
            issues.append((row.case_id, "positif sans voxel csPCa", 1, n))
        elif row.cspca == 0 and n > 0:
            issues.append((row.case_id, "négatif avec voxels csPCa", 0, n))
    return pd.DataFrame(issues, columns=["case_id", "probleme", "cspca", "n_voxels"])


def table_3_2(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduit la Table 3.2 du rapport (examens index par centre) — vérification des données."""
    idx = df[df.is_index == 1]
    rows = {
        "Index examinations (patients)": idx.groupby("center").size(),
        "csPCa-positive": idx[idx.cspca == 1].groupby("center").size(),
        "Negative": idx[idx.cspca == 0].groupby("center").size(),
        "of which MRI-only (no tissue sampling)": idx[(idx.cspca == 0) & (idx.histology_verified == 0)].groupby("center").size(),
        "Histology-verified subset": idx[idx.histology_verified == 1].groupby("center").size(),
    }
    t = pd.DataFrame(rows).T.fillna(0).astype(int)
    t["Total"] = t.sum(axis=1)
    return t
