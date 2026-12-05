"""API locale d'inférence (FastAPI) — pour intégrer le modèle à un poste de lecture ou un PACS local.

Pourquoi une API : un logiciel tiers (visualiseur, script hospitalier) envoie le chemin d'un examen et reçoit
  le rapport JSON, sans connaître Python ni PyTorch. Écoute UNIQUEMENT sur 127.0.0.1 (aucune exposition réseau :
  les images restent sur la machine, règle 5). Les chemins sont des dossiers LOCAUX ; aucun envoi de fichier.
Lancement : set CSPCA_MODEL_DIR=outputs\runs\\P\f05\\draw0  puis
            uvicorn serve.app:app --host 127.0.0.1 --port 8000      (doc interactive : http://127.0.0.1:8000/docs)
"""
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cspca.config import load_config  # noqa: E402
from cspca.inference import find_sequences, load_ensemble, predict_exam  # noqa: E402

app = FastAPI(title="cspca — détection csPCa (recherche)", version="0.2.0")
_state: dict = {}


class Request(BaseModel):
    exam_dir: str
    gland_path: str | None = None
    passes: int | None = None      # passes MC par modèle ; None = celles de la calibration (D-37)


def _members():
    if "members" not in _state:
        md = os.environ.get("CSPCA_MODEL_DIR")
        if not md:
            raise HTTPException(500, "Variable CSPCA_MODEL_DIR non définie")
        _state["cfg"] = load_config(os.environ.get("CSPCA_CONFIG"))
        _state["members"] = load_ensemble(Path(md), _state["cfg"], os.environ.get("CSPCA_EXP", "P"))
    return _state["members"], _state["cfg"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "members" in _state}


@app.post("/predict")
def predict(req: Request):
    members, cfg = _members()
    try:
        r = predict_exam(members, find_sequences(Path(req.exam_dir)), cfg, req.passes, req.gland_path)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    r.pop("_prob_map")
    return r
