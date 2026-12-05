"""Suivi des expériences avec MLflow (MLOps).

Quoi : chaque run (SSL, entraînement, prédiction, évaluation) devient un « run » MLflow contenant
  - les PARAMÈTRES (configuration YAML aplatie + configuration d'expérience + fold/fraction/tirage),
  - les MÉTRIQUES par époque (pertes, poids de tâches, λ_u, seuils d'entropie) et finales (AUROC, Dice, ECE…),
  - les ARTEFACTS (config.yaml, history.json, run_info.json, summary.json, poids du modèle),
  - des TAGS de traçabilité (empreinte du code, version de PyTorch, machine, commit git si disponible).
Pourquoi : ~300 runs dans la campagne complète ; sans registre central, impossible de savoir quel fichier de
  poids correspond à quelle configuration, ni de comparer les runs. MLflow est le standard ouvert (gratuit,
  local, sans compte) ; alternatives : Weights & Biases (cloud, compte requis — contraire à la règle 5 pour
  les données camerounaises), TensorBoard (courbes seulement, pas de registre de modèles), Neptune/Comet (payants).
Comment : MLflow est OPTIONNEL. Si le paquet est absent ou CSPCA_MLFLOW=0, toutes les fonctions deviennent
  des no-op : le pipeline scientifique ne dépend jamais de MLflow (les fichiers JSON/CSV restent la source de vérité).
  Dépôt par défaut : base SQLite <dossier parent de outputs>/mlruns/mlflow.db + artefacts dans mlruns/artifacts
  (MLflow ≥ 3 refuse l'ancien stockage par fichiers). Serveur : MLFLOW_TRACKING_URI=http://127.0.0.1:5000.
"""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # message d'aide MLflow inutile ici
try:  # MLflow est facultatif
    import mlflow  # type: ignore
except Exception:  # pragma: no cover - dépend de l'environnement
    mlflow = None


def enabled() -> bool:
    return mlflow is not None and os.environ.get("CSPCA_MLFLOW", "1") != "0"


def code_fingerprint() -> str:
    """Empreinte SHA-1 (12 caractères) de tous les .py de src/ et scripts/ : identifie la version exacte du code
    même sans git (le projet peut être copié sur Kaggle sans l'historique)."""
    h = hashlib.sha1()
    for d in ("src", "scripts"):
        for p in sorted((ROOT / d).rglob("*.py")):
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
                                       text=True, timeout=5).strip()
    except Exception:
        return None


def flatten(d: dict, prefix: str = "") -> dict:
    """{'train': {'lr': 0.01}} -> {'train.lr': 0.01} ; listes converties en texte (MLflow : valeurs ≤ 6000 car.)."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = str(v)[:500] if isinstance(v, (list, tuple)) else v
    return out


def store_dir(cfg: dict | None = None) -> Path:
    return (Path((cfg or {}).get("paths", {}).get("output_dir", ROOT / "outputs")).parent / "mlruns").resolve()


def _setup(cfg: dict | None, experiment: str):
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    art = None
    if not uri:
        d = store_dir(cfg); d.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{(d / 'mlflow.db').as_posix()}"
        art = (d / "artifacts" / experiment).as_uri()
    elif uri.startswith("sqlite:///"):
        art = (Path(uri[len("sqlite:///"):]).parent / "artifacts" / experiment).resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        try:
            mlflow.create_experiment(experiment, artifact_location=art)
        except Exception:   # créée entre-temps par un run parallèle
            pass
    mlflow.set_experiment(experiment)


@contextmanager
def start_run(experiment: str, run_name: str, cfg: dict | None = None, params: dict | None = None,
              tags: dict | None = None, resume_file: Path | None = None):
    """Ouvre un run MLflow (ou rien si MLflow est désactivé).

    resume_file : fichier où l'identifiant du run est mémorisé ; un entraînement repris avec --resume
    continue ainsi le MÊME run MLflow au lieu d'en créer un second (courbes continues).
    """
    if not enabled():
        yield None
        return
    _setup(cfg, experiment)
    run_id = None
    if resume_file is not None and Path(resume_file).exists():
        run_id = Path(resume_file).read_text().strip() or None
    try:
        run = mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name)
    except Exception:  # identifiant obsolète (dépôt mlruns supprimé) : nouveau run
        run = mlflow.start_run(run_name=run_name)
    try:
        if resume_file is not None:
            Path(resume_file).parent.mkdir(parents=True, exist_ok=True)
            Path(resume_file).write_text(run.info.run_id)
        if run_id is None:
            p = {}
            if cfg:
                p.update(flatten(cfg))
            if params:
                p.update(flatten(params))
            p = {k: v for k, v in p.items() if not k.startswith("paths.")}  # chemins locaux : pas des hyperparamètres
            items = list(p.items())
            for i in range(0, len(items), 90):  # limite de 100 paramètres par appel
                mlflow.log_params(dict(items[i:i + 90]))
            import torch
            mlflow.set_tags({"code_fingerprint": code_fingerprint(), "git_commit": _git_commit() or "none",
                             "torch": torch.__version__, "cuda": str(torch.cuda.is_available()),
                             "host": platform.node(), "python": platform.python_version(), **(tags or {})})
        yield run
    finally:
        mlflow.end_run()


def log_metrics(metrics: dict, step: int | None = None) -> None:
    if not enabled() or mlflow.active_run() is None:
        return
    clean = {k.replace("/", "_"): float(v) for k, v in flatten(metrics).items()
             if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}  # v == v : écarte NaN
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_artifacts(paths, artifact_path: str | None = None) -> None:
    if not enabled() or mlflow.active_run() is None:
        return
    for p in paths:
        p = Path(p)
        if p.is_file():
            mlflow.log_artifact(str(p), artifact_path)
        elif p.is_dir():
            mlflow.log_artifacts(str(p), artifact_path)
