# Equivalent PowerShell du Makefile. Usage : .\tasks.ps1 -Task train -Exp P -Fold 0 -Frac 0.05
param(
    [string]$Task = "help",
    [string]$Config = "configs/default.yaml",
    [string]$DataRoot = "E:\dataset",
    [string]$Exp = "P",
    [int]$Fold = 0,
    [string]$Frac = "0.05",
    [int]$Draw = 0,
    [string]$Campaign = "configs/campaigns/full_tierA.yaml"
)
$ErrorActionPreference = "Stop"
$Py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }

# Table des cibles : description francaise + commande.
$T = [ordered]@{
    "help"           = @("Affiche cette aide", { })
    "install"        = @("Installe le projet et les outils de dev (CPU)", { & $Py -m pip install -r requirements-dev.txt; & $Py -m pip install -e . })
    "install-gpu"    = @("Installe les extras GPU (nnunetv2, picai_eval, mlflow, monai)", { & $Py -m pip install -r requirements-gpu.txt; & $Py -m pip install -e . })
    "test"           = @("Lance la suite pytest (donnees synthetiques)", { & $Py -m pytest -q })
    "lint"           = @("Verifie le code avec ruff", { & $Py -m ruff check src scripts tests })
    "smoke"          = @("Test de bout en bout synthetique (necessite bash/Git Bash)", { bash scripts/run_smoke.sh })
    "inventory"      = @("Etape 00 : inventaire du dataset", { & $Py scripts/00_inventory.py --config $Config --data-root $DataRoot })
    "cases"          = @("Etape 01 : table des cas + verification des masques", { & $Py scripts/01_prepare_cases.py --config $Config --data-root $DataRoot --verify-masks })
    "splits"         = @("Etape 02 : splits par patient", { & $Py scripts/02_make_splits.py --config $Config --data-root $DataRoot })
    "preprocess"     = @("Etape 03 : pretraitement", { & $Py scripts/03_preprocess.py --config $Config --data-root $DataRoot })
    "p158"           = @("Etape 12 : preparation de Prostate158 (externe)", { & $Py scripts/12_prepare_prostate158.py --config $Config --data-root $DataRoot })
    "ssl"            = @("Etape 04 : pre-entrainement SSL (-Fold k)", { & $Py scripts/04_pretrain_ssl.py --config $Config --fold $Fold })
    "train"          = @("Etape 05 : entrainement (-Exp -Fold -Frac -Draw)", { & $Py scripts/05_train.py --config $Config --exp $Exp --fold $Fold --fraction $Frac --draw $Draw })
    "predict"        = @("Etape 06 : predictions + incertitude", { & $Py scripts/06_predict.py --config $Config --exp $Exp --fold $Fold --fraction $Frac --draw $Draw })
    "evaluate"       = @("Etape 07 : evaluation agregee (-Exp -Frac)", { & $Py scripts/07_evaluate.py --config $Config --exp $Exp --fraction $Frac })
    "xai"            = @("Etape 08 : explicabilite", { & $Py scripts/08_xai.py --config $Config --exp $Exp --fold $Fold --fraction $Frac })
    "robustness"     = @("Etape 10 : robustesse aux perturbations", { & $Py scripts/10_robustness.py --config $Config --exp $Exp --fold $Fold --fraction $Frac })
    "external"       = @("Etape 13 : validation externe Prostate158", { & $Py scripts/13_external_p158.py --config $Config --exp $Exp --fraction $Frac })
    "confirmatory"   = @("Etape 11 : analyses confirmatoires H1/H2", { & $Py scripts/11_confirmatory.py --config $Config })
    "campaign"       = @("Lance une campagne (-Campaign configs/campaigns/<nom>.yaml)", { & $Py scripts/run_campaign.py --campaign $Campaign })
    "mlflow-ui"      = @("Interface MLflow locale sur http://127.0.0.1:5000", { & $Py -m mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts --host 127.0.0.1 --port 5000 })
    "download-picai" = @("Telecharge PI-CAI vers -DataRoot", { & $Py scripts/download_picai.py --data-root $DataRoot })
    "pdf"            = @("Construit le PDF de la documentation", { & $Py scripts/build_pdf.py })
    "clean"          = @("Supprime caches et sorties de smoke test uniquement", {
            Get-ChildItem -Recurse -Directory -Filter __pycache__ -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -notmatch "\\\.venv\\" } | Remove-Item -Recurse -Force
            Remove-Item -Recurse -Force .pytest_cache, work_smoke, outputs_smoke -ErrorAction SilentlyContinue })
}

if ($Task -eq "help" -or -not $T.Contains($Task)) {
    if ($Task -ne "help") { Write-Host "Tache inconnue : $Task" -ForegroundColor Yellow }
    foreach ($k in $T.Keys) { "{0,-15} {1}" -f $k, $T[$k][0] }
    return
}
& $T[$Task][1]
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
