# Entrainement sur Kaggle (GPU T4)

Quota : environ 30 h de GPU par semaine, sessions de 12 h maximum. `train_kaggle.py` limite chaque
session a 11 h (`--time-budget-h 11.0`) : la campagne s'arrete proprement puis reprend a la session suivante.

## Etapes

1. **Dataset de code** : depuis la racine du projet, preparer un dossier propre (sans `work*`, `outputs*`,
   `dataset`, `.venv`) contenant `pyproject.toml`, `requirements.txt`, `src/`, `scripts/`, `configs/`, puis
   `kaggle datasets init -p <dossier>` (editer `id` = `<user>/cspca-code`) et `kaggle datasets create -p <dossier> -r zip`.
   Mise a jour : `kaggle datasets version -p <dossier> -m "message" -r zip`.
2. **Dataset pretraite** : creer `cspca-preprocessed` contenant `preprocessed/`, `cases.csv`, `splits.csv`
   (issus de `work/` apres les etapes 00-03). Meme procedure `kaggle datasets create`. Rappel : les images
   camerounaises ne sont jamais envoyees sur Kaggle (donnees PI-CAI / Prostate158 uniquement).
3. **Notebook** : creer un notebook Kaggle, Settings > Accelerator > **GPU T4**, Internet active
   (pour `pip install`).
4. **Entrees** : Add Input > `cspca-code`, `cspca-preprocessed` et, a partir de la 2e session, `cspca-outputs`.
5. **Execution** : copier `train_kaggle.py` dans une cellule (ou l'ajouter au dataset de code) et lancer
   `%run /kaggle/input/cspca-code/kaggle/train_kaggle.py configs/campaigns/<nom>.yaml`.
6. **Sauvegarde** : cliquer **Save Version > Save & Run All (Commit)** pour que `/kaggle/working/outputs`
   (et `mlruns`) soient conserves comme sortie du notebook.
7. **Telechargement** : onglet Output du notebook, ou `kaggle kernels output <user>/<notebook> -p ./kaggle_out`.

## Reprise (session suivante)

1. Publier la sortie precedente comme dataset : `cspca-outputs` (dossier contenant `outputs/`),
   via `kaggle datasets create` ou "New Dataset" depuis l'onglet Output.
2. Rattacher `cspca-outputs` comme entree : le script recopie son contenu vers `outputs/` au demarrage.
3. Relancer la meme commande : les runs termines sont ignores, les runs interrompus reprennent (`--resume`).

## Rappels

- Aucun masque au-dela du budget `f` simule n'est utilise ; checkpoint final uniquement.
- `scripts/run_campaign.py` doit exister dans le dataset de code (campagnes dans `configs/campaigns/`).
- Surveiller le quota (Profil > Settings > GPU) avant de lancer une longue campagne.
