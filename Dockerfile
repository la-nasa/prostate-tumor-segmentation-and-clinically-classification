# Image GPU d'entrainement (Kaggle/serveur). Reproductibilite : version de base figee.
# Base PyTorch + CUDA 12.1 : evite d'installer torch/CUDA a la main (taille, compatibilite).
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# Pas de .pyc, logs non bufferises (utile pour suivre un long entrainement).
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# Bibliotheques systeme requises par SimpleITK / matplotlib (lecture NIfTI/MHA, figures).
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Utilisateur non-root : evite d'ecrire des fichiers root dans les volumes montes.
RUN useradd -m -u 1000 cspca
WORKDIR /app

# Dependances d'abord (couche en cache tant que requirements.txt ne change pas).
# La ligne torch est ignoree : torch est deja fourni (avec CUDA) par l'image de base.
COPY requirements.txt ./
RUN grep -v -i '^torch' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt

# Extras optionnels (evaluation PI-CAI, nnU-Net, MLflow). Desactivables : --build-arg WITH_EXTRAS=0
ARG WITH_EXTRAS=1
RUN if [ "$WITH_EXTRAS" = "1" ]; then pip install nnunetv2 picai_eval 'mlflow>=3,<4'; fi

# Code du projet, installe en mode editable pour que `import cspca` fonctionne partout.
COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY serve ./serve
RUN pip install -e . --no-deps

# Chemins par defaut : dataset monte en lecture seule, suivi MLflow local au conteneur.
ENV CSPCA_DATA_ROOT=/data MLFLOW_TRACKING_URI=sqlite:////app/mlruns/mlflow.db
RUN mkdir -p /data /app/work /app/outputs /app/mlruns && chown -R cspca:cspca /app
VOLUME ["/data", "/app/work", "/app/outputs", "/app/mlruns"]

USER cspca
# Commande par defaut : aide ; surcharger avec `python scripts/05_train.py ...` ou run_campaign.py.
CMD ["python", "scripts/05_train.py", "--help"]
