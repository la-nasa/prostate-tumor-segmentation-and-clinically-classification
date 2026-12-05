"""Lanceur Kaggle (GPU T4) : a coller/executer dans une cellule de notebook.

Usage : %run train_kaggle.py configs/campaigns/<nom>.yaml
        ou : CAMPAIGN=configs/campaigns/<nom>.yaml python train_kaggle.py

Entrees Kaggle attendues :
  /kaggle/input/cspca-code          code du projet (pyproject.toml, src/, scripts/, configs/)
  /kaggle/input/cspca-preprocessed  work/preprocessed + cases.csv + splits.csv
  /kaggle/input/cspca-outputs       (optionnel) outputs de la session precedente, pour reprendre
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

IN = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
CODE_IN = IN / "cspca-code"
PRE_IN = IN / "cspca-preprocessed"
OUT_IN = IN / "cspca-outputs"
TIME_BUDGET_H = "11.0"  # marge sous la limite de 12 h par session Kaggle


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    campaign = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CAMPAIGN")
    if not campaign:
        sys.exit("Indiquer la campagne : train_kaggle.py configs/campaigns/<nom>.yaml")
    if not CODE_IN.is_dir():
        sys.exit(f"Dataset de code introuvable : {CODE_IN}")

    # 1. Copie du code (les inputs sont en lecture seule) puis installation.
    proj = WORKING / "project"
    if proj.exists():
        shutil.rmtree(proj)
    shutil.copytree(CODE_IN, proj)
    run([sys.executable, "-m", "pip", "install", "-q", "-e", str(proj)])
    run([sys.executable, "-m", "pip", "install", "-q", "mlflow", "picai_eval", "nnunetv2"])

    # 2. Repertoires de travail : work/ et outputs/ dans /kaggle/working (seul dossier sauvegarde).
    work, outputs = proj / "work", proj / "outputs"
    work.mkdir(exist_ok=True)
    outputs.mkdir(exist_ok=True)

    # 3. Donnees pretraitees : lien symbolique (evite de copier des dizaines de Go), CSV copies.
    pre = work / "preprocessed"
    if pre.exists() or pre.is_symlink():
        pre.unlink() if pre.is_symlink() else shutil.rmtree(pre)
    src_pre = PRE_IN / "preprocessed" if (PRE_IN / "preprocessed").is_dir() else PRE_IN
    pre.symlink_to(src_pre, target_is_directory=True)
    p158 = PRE_IN / "preprocessed_p158"          # evaluation externe Prostate158 (optionnelle)
    if p158.is_dir() and not (work / "preprocessed_p158").exists():
        (work / "preprocessed_p158").symlink_to(p158, target_is_directory=True)
    for name in ("cases.csv", "splits.csv", "cases_p158.csv"):
        f = PRE_IN / name
        if not f.exists():
            f = PRE_IN / "work" / name
        if f.exists():
            shutil.copy2(f, work / name)
        else:
            print(f"ATTENTION : {name} introuvable dans {PRE_IN}")

    # 4. Reprise : recopie des sorties de la session precedente (checkpoints, predictions).
    if OUT_IN.is_dir():
        src = OUT_IN / "outputs" if (OUT_IN / "outputs").is_dir() else OUT_IN
        shutil.copytree(src, outputs, dirs_exist_ok=True)
        print(f"Reprise depuis {src}")

    # 5. Suivi MLflow local (sauvegarde avec les sorties Kaggle).
    env = dict(os.environ, MLFLOW_TRACKING_URI="sqlite:////kaggle/working/mlruns/mlflow.db",
               CSPCA_WORK_DIR=str(work), CSPCA_OUTPUT_DIR=str(outputs))

    # 6. Campagne : arret propre apres 11 h, reprise a la session suivante.
    run([sys.executable, "scripts/run_campaign.py", "--campaign", campaign,
         "--time-budget-h", TIME_BUDGET_H, "--parallel", "1"], cwd=proj, env=env)

    # 7. Sorties a telecharger : /kaggle/working/outputs (lien pratique vers le dossier du projet).
    link = WORKING / "outputs"
    if not link.exists():
        link.symlink_to(outputs, target_is_directory=True)
    print("Termine. Sauvegarder la version du notebook (Save Version) pour conserver les sorties.")


if __name__ == "__main__":
    main()
