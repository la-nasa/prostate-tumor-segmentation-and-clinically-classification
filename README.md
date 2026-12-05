# Segmentation et classification csPCa sous pénurie extrême d'annotations

Code du mémoire MSc (Université de Buea) de KEMO TCHOUTA David Laurey. Le cadre est un réseau
multitâche 3D sur IRM biparamétrique (T2W, ADC, HBV) :
- il **segmente** les lésions de cancer cliniquement significatif (csPCa, ISUP ≥ 2) ;
- il **classe** chaque examen (csPCa oui/non) ;
- il s'entraîne avec **5 % à 50 %** seulement des masques de lésion (pré-entraînement auto-supervisé + mean teacher filtré par l'entropie) ;
- il **réfère** les cas incertains (MC dropout, mise à l'échelle par température, prédiction conforme de Mondrian) ;
- il **explique** ses décisions (Grad-CAM, LayerCAM, Integrated Gradients) et teste la fidélité de ces explications.

> **État : implémenté, testé (24 tests + bout en bout synthétique), vérifié sur les vraies données PI-CAI
> (Table 3.2 reproduite, 1 500 masques contrôlés). Aucun résultat scientifique n'existe tant qu'une campagne
> d'entraînement n'a pas écrit `outputs/eval/`.** Avancement : `docs/TASKS.md`.
>
> **Document de synthèse complet (PDF)** : `docs/Projet_csPCa_documentation.pdf` (`python scripts/build_pdf.py`).
> **Livre de méthodologie (PDF, 149 pages, exercices corrigés)** : `docs/Livre_methodologie_csPCa.pdf` (`python scripts/build_book.py`).

## Plan de lecture (pour maîtriser chaque étape)

| # | Étape | Script | Code principal | Guide |
|---|---|---|---|---|
| 0 | Inventaire du dataset (`E:\dataset`) | `scripts/00_inventory.py` | `src/cspca/data/labels.py` | [docs/01](docs/01_donnees_labels.md) |
| 1 | Table des examens, règle csPCa, Table 3.2 | `scripts/01_prepare_cases.py` | `data/labels.py` | [docs/01](docs/01_donnees_labels.md) |
| 2 | Folds par patient, simulation de la pénurie | `scripts/02_make_splits.py` | `data/splits.py` | [docs/02](docs/02_splits_penurie.md) |
| 3 | Prétraitement | `scripts/03_preprocess.py` | `data/preprocess.py`, `data/augment.py` | [docs/03](docs/03_pretraitement.md) |
| 4 | Pré-entraînement SSL | `scripts/04_pretrain_ssl.py` | `models/ssl.py`, `train/pretrain.py` | [docs/05](docs/05_entrainement.md) |
| 5 | Entraînement (P, B2–B4, A1–A7, S2) | `scripts/05_train.py` | `models/network.py`, `train/trainer.py`, `train/losses.py` | [docs/04](docs/04_architecture.md), [docs/05](docs/05_entrainement.md) |
| 5b | Baseline nnU-Net (B1) | `scripts/export_nnunet.py` | — | [docs/05](docs/05_entrainement.md) |
| 6 | Prédictions MC dropout | `scripts/06_predict.py` | `uncertainty/core.py` | [docs/06](docs/06_incertitude.md) |
| 7 | Évaluation hors-fold, calibration, conformal, référencement | `scripts/07_evaluate.py` | `uncertainty/core.py`, `eval/metrics.py` | [docs/06](docs/06_incertitude.md), [docs/08](docs/08_evaluation_statistiques.md) |
| 8 | Explicabilité (H3) | `scripts/08_xai.py` | `xai/explain.py` | [docs/07](docs/07_explicabilite.md) |
| 9 | Inférence sur le processeur du laptop | `scripts/09_cpu_benchmark.py` | — | [docs/09](docs/09_installation_execution.md) |
| 10 | Robustesse R1 | `scripts/10_robustness.py` | `eval/robustness.py` | [docs/08](docs/08_evaluation_statistiques.md) |
| 11 | Tests confirmatoires + Holm | `scripts/11_confirmatory.py` | `eval/metrics.py` | [docs/08](docs/08_evaluation_statistiques.md) |
| 12–13 | Prostate158 : préparation, évaluation externe | `scripts/12_prepare_prostate158.py`, `scripts/13_external_p158.py` | `uncertainty/core.py` | [docs/08](docs/08_evaluation_statistiques.md) |
| 14 | Inférence de déploiement (examen brut → rapport + carte) | `scripts/14_infer.py`, `serve/app.py` | `inference.py` | [docs/12](docs/12_mlops.md) |
| 15 | Surveillance de dérive | `scripts/15_drift.py` | `monitoring/drift.py` | [docs/12](docs/12_mlops.md) |
| ★ | Campagne complète (tout le plan, reprenable) | `scripts/run_campaign.py` + `configs/campaigns/*.yaml` | `tracking.py` (MLflow) | [docs/12](docs/12_mlops.md), [docs/13](docs/13_commandes.md) |

Documents transverses : [docs/RAPPORT_PROJET.md](docs/RAPPORT_PROJET.md) (synthèse et justification des choix),
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/13_commandes.md](docs/13_commandes.md) (toutes les commandes),
[docs/14_depannage.md](docs/14_depannage.md) (erreurs et solutions), [docs/12_mlops.md](docs/12_mlops.md),
[docs/00_vue_ensemble.md](docs/00_vue_ensemble.md) (le projet en une page, du rapport au code),
[docs/DECISIONS.md](docs/DECISIONS.md) (choix d'implémentation et pourquoi), [docs/TASKS.md](docs/TASKS.md) (avancement),
[docs/TEST_REPORT.md](docs/TEST_REPORT.md) (tests exécutés), [docs/10_cohorte_ethique.md](docs/10_cohorte_ethique.md),
[docs/GLOSSAIRE.md](docs/GLOSSAIRE.md).

## Démarrage rapide (Windows, laptop, dataset sur `E:\dataset`)

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
```bash
pip install -r requirements.txt
```
```bash
pip install -e .
```
```bash
python -m pytest -q
```
```bash
python scripts/00_inventory.py --data-root E:\dataset
```
```bash
python scripts/01_prepare_cases.py --data-root E:\dataset --verify-masks
```

Puis tout le plan d'expériences en une commande (reprenable, suivi dans MLflow) :
```bash
python scripts/run_campaign.py --campaign configs/campaigns/full_tierA.yaml --dry-run
```
```bash
python scripts/run_campaign.py --campaign configs/campaigns/full_all.yaml
```
```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts --host 127.0.0.1 --port 5000
```
Équivalents : `make <cible>` (Linux/Kaggle/Docker) et `.	asks.ps1 -Task <cible>` (PowerShell). Kaggle : `kaggle/README.md`.

## Tester toute la chaîne sans les vraies données

`bash scripts/run_smoke.sh` crée un mini-dataset synthétique ayant la structure de PI-CAI et exécute les étapes 0 à 11
avec `configs/smoke.yaml` (quelques minutes sur CPU). Les chiffres obtenus n'ont **aucune valeur scientifique** ; le test vérifie
seulement que chaque étape s'exécute.

## Structure

```
configs/       default.yaml (protocole complet, Table B.1), pilot_cpu.yaml, smoke.yaml, campaigns/*.yaml
src/cspca/     data/ models/ train/ uncertainty/ xai/ eval/ monitoring/ inference.py tracking.py pipeline.py config.py
scripts/       00..15 (une étape = un script), run_campaign.py, download_picai.py, package_kaggle.py,
               export_nnunet.py, build_pdf.py, make_synthetic.py, run_smoke.sh
serve/         API FastAPI locale (127.0.0.1)
kaggle/        lanceur GPU Kaggle + mode d'emploi
tests/         test_units.py, test_pipeline.py, test_mlops.py
docs/          synthèse, architecture, commandes, dépannage, MLOps, guides pédagogiques, décisions
Dockerfile*, docker-compose.yml, Makefile, tasks.ps1, dvc.yaml, .github/workflows/ci.yml, .pre-commit-config.yaml
```
