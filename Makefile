# Makefile (Linux / Kaggle / Docker). `make help` liste les cibles.
PY         ?= python
CONFIG     ?= configs/default.yaml
DATA_ROOT  ?= ./data
EXP        ?= P
FOLD       ?= 0
FRAC       ?= 0.05
DRAW       ?= 0
CAMPAIGN   ?= configs/campaigns/full_tierA.yaml
C          = --config $(CONFIG)

.PHONY: help install install-gpu test lint smoke inventory cases splits preprocess p158 ssl train predict \
        evaluate xai robustness external confirmatory campaign mlflow-ui download-picai pdf clean

help: ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

install: ## Installe le projet et les outils de dev (CPU)
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .

install-gpu: ## Installe les extras GPU (nnunetv2, picai_eval, mlflow, monai)
	$(PY) -m pip install -r requirements-gpu.txt && $(PY) -m pip install -e .

test: ## Lance la suite pytest (donnees synthetiques)
	$(PY) -m pytest -q

lint: ## Verifie le code avec ruff
	ruff check src scripts tests

smoke: ## Test de bout en bout sur donnees synthetiques
	bash scripts/run_smoke.sh

inventory: ## Etape 00 : inventaire du dataset
	$(PY) scripts/00_inventory.py $(C) --data-root $(DATA_ROOT)

cases: ## Etape 01 : table des cas + verification des masques
	$(PY) scripts/01_prepare_cases.py $(C) --data-root $(DATA_ROOT) --verify-masks

splits: ## Etape 02 : splits par patient
	$(PY) scripts/02_make_splits.py $(C) --data-root $(DATA_ROOT)

preprocess: ## Etape 03 : pretraitement (reechantillonnage, recadrage)
	$(PY) scripts/03_preprocess.py $(C) --data-root $(DATA_ROOT)

p158: ## Etape 12 : preparation de Prostate158 (externe)
	$(PY) scripts/12_prepare_prostate158.py $(C) --data-root $(DATA_ROOT)

ssl: ## Etape 04 : pre-entrainement SSL (FOLD=k)
	$(PY) scripts/04_pretrain_ssl.py $(C) --fold $(FOLD)

train: ## Etape 05 : entrainement (EXP= FOLD= FRAC= DRAW=)
	$(PY) scripts/05_train.py $(C) --exp $(EXP) --fold $(FOLD) --fraction $(FRAC) --draw $(DRAW)

predict: ## Etape 06 : predictions + incertitude (EXP= FOLD= FRAC= DRAW=)
	$(PY) scripts/06_predict.py $(C) --exp $(EXP) --fold $(FOLD) --fraction $(FRAC) --draw $(DRAW)

evaluate: ## Etape 07 : evaluation agregee (EXP= FRAC=)
	$(PY) scripts/07_evaluate.py $(C) --exp $(EXP) --fraction $(FRAC)

xai: ## Etape 08 : explicabilite (EXP= FOLD= FRAC=)
	$(PY) scripts/08_xai.py $(C) --exp $(EXP) --fold $(FOLD) --fraction $(FRAC)

robustness: ## Etape 10 : robustesse aux perturbations
	$(PY) scripts/10_robustness.py $(C) --exp $(EXP) --fold $(FOLD) --fraction $(FRAC)

external: ## Etape 13 : validation externe Prostate158 (EXP= FRAC=)
	$(PY) scripts/13_external_p158.py $(C) --exp $(EXP) --fraction $(FRAC)

confirmatory: ## Etape 11 : analyses confirmatoires H1/H2
	$(PY) scripts/11_confirmatory.py $(C)

campaign: ## Lance une campagne (CAMPAIGN=configs/campaigns/<nom>.yaml)
	$(PY) scripts/run_campaign.py --campaign $(CAMPAIGN)

mlflow-ui: ## Interface MLflow locale sur http://127.0.0.1:5000
	mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts --host 127.0.0.1 --port 5000

download-picai: ## Telecharge PI-CAI vers DATA_ROOT
	$(PY) scripts/download_picai.py --data-root $(DATA_ROOT)

pdf: ## Construit le PDF de la documentation
	$(PY) scripts/build_pdf.py

clean: ## Supprime caches et sorties de smoke test uniquement
	find . -path ./.venv -prune -o -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache work_smoke outputs_smoke
