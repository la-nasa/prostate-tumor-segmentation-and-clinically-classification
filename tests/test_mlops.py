"""Tests de la couche MLOps : suivi MLflow, orchestrateur de campagne, surveillance de dérive, inférence brute."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from cspca import tracking  # noqa: E402
from cspca.config import load_config  # noqa: E402
from cspca.monitoring.drift import drift_report, psi  # noqa: E402


def test_flatten_and_fingerprint():
    f = tracking.flatten({"a": {"b": 1, "c": [1, 2]}, "d": "x"})
    assert f == {"a.b": 1, "a.c": "[1, 2]", "d": "x"}
    assert len(tracking.code_fingerprint()) == 12


@pytest.mark.skipif(tracking.mlflow is None, reason="mlflow non installé")
def test_mlflow_run_is_resumed(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("CSPCA_MLFLOW", "1")
    rid = tmp_path / "run_id.txt"
    with tracking.start_run("test", "r", {"train": {"lr": 0.01}}, resume_file=rid) as r1:
        tracking.log_metrics({"loss": 1.0, "nan": float("nan")}, step=1)
    with tracking.start_run("test", "r", resume_file=rid) as r2:      # reprise --resume : même run
        tracking.log_metrics({"loss": 0.5}, step=2)
    assert r1.info.run_id == r2.info.run_id
    hist = tracking.mlflow.tracking.MlflowClient().get_metric_history(r1.info.run_id, "loss")
    assert [m.value for m in hist] == [1.0, 0.5]


def test_tracking_disabled_is_noop(monkeypatch):
    monkeypatch.setenv("CSPCA_MLFLOW", "0")
    with tracking.start_run("x", "y") as r:
        tracking.log_metrics({"a": 1})
    assert r is None


def test_psi_properties():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.05
    assert psi(ref, rng.normal(1.5, 1, 2000)) > 0.25
    assert psi(np.full(50, 3.0), np.full(10, 3.0)) == 0.0
    assert psi(np.full(50, 3.0), np.full(10, 5.0)) == np.inf


def test_drift_report_flags_major_shift():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"spacing_z": np.full(300, 3.0), "adc_median_gland": rng.normal(1200, 150, 300)})
    new = pd.DataFrame({"spacing_z": np.full(40, 5.0), "adc_median_gland": rng.normal(1210, 150, 40)})
    rep = drift_report(ref, new).set_index("feature")
    assert rep.loc["spacing_z", "level"] == "MAJEURE"
    assert rep.loc["adc_median_gland", "level"] == "stable"


def test_campaign_graph_is_topological():
    import yaml
    from run_campaign import build_jobs
    c = yaml.safe_load(open(ROOT / "configs/campaigns/full_tierA.yaml", encoding="utf-8"))
    c["nnunet"] = {"enabled": False}
    cfg = load_config(c["config"])
    jobs = build_jobs(c, cfg, c["config"])
    names = [j.name for j in jobs]
    assert len(names) == len(set(names))
    pos = {n: i for i, n in enumerate(names)}
    for j in jobs:                                   # dépendances toujours avant : pas d'interblocage
        assert all(pos[d] < pos[j.name] for d in j.deps if d in pos), j.name
    assert not any(n.startswith("train_B2_f05") for n in names)          # B2 seulement à fmax
    assert sum(n.startswith("train_P_") for n in names) == 10            # 2 fractions × 5 folds
    assert names.index("train_P_f05_d0_k0") < names.index("train_P_f20_d0_k0")   # 5 % d'abord


def _write(arr, spacing, path):
    im = sitk.GetImageFromArray(arr.astype(np.float32)); im.SetSpacing(spacing); sitk.WriteImage(im, str(path))


def test_inference_on_raw_exam(tmp_path):
    import torch

    from cspca.inference import find_sequences, predict_exam
    from cspca.models.network import build_model
    cfg = load_config(ROOT / "configs/smoke.yaml")
    rng = np.random.default_rng(0)
    ex = tmp_path / "patient001"; ex.mkdir()
    _write(rng.normal(300, 50, (12, 80, 80)), (0.6, 0.6, 3.0), ex / "p_t2w.mha")      # pixel ≠ grille 0,5 mm
    _write(rng.normal(1200, 100, (12, 48, 48)), (1.0, 1.0, 3.0), ex / "p_adc.mha")
    _write(rng.normal(50, 10, (12, 48, 48)), (1.0, 1.0, 3.0), ex / "p_hbv.mha")
    torch.manual_seed(0)
    m = build_model(cfg).eval()
    members = [{"fold": f"fold{k}", "model": m, "T": 1.0, "thr": 0.5, "conf": {0: 0.5, 1: 0.5}, "H_refer": 0.6}
               for k in range(2)]
    r = predict_exam(members, find_sequences(ex), cfg, passes=2)
    pm = r.pop("_prob_map")
    assert pm.GetSize() == (80, 80, 12) and np.allclose(pm.GetSpacing(), (0.6, 0.6, 3.0))   # espace T2W d'origine
    assert 0 <= r["p_cspca"] <= 1 and r["decision"] in ("POSITIF", "NÉGATIF", "RÉFÉRER")
    assert set(r["features"]) >= {"spacing_z", "adc_median_gland", "p_cspca", "entropy"}
    assert abs(r["features"]["spacing_x"] - 0.6) < 1e-6        # en-tête d'origine, pas la grille rééchantillonnée
    # modèle aléatoire : glande non trouvée ou volume implausible → l'examen doit être RÉFÉRÉ avec la raison (D-37)
    if not r["gland_localization_ok"] or r["gland_warnings"]:
        assert r["decision"] == "RÉFÉRER" and r["refer_reasons"]


def test_member_passes_budget():
    from cspca.inference import member_passes
    cfg = load_config(ROOT / "configs/default.yaml")
    assert member_passes(cfg, 1) == 20 and member_passes(cfg, 5) == 4 and member_passes(cfg, 10) == 4


def test_threshold_at_sensitivity_exact():
    from cspca.eval.metrics import threshold_at_sensitivity
    for n in (10, 20, 30, 37, 50):                 # multiples de 10 : ancien bug d'arrondi flottant
        p = np.linspace(0.01, 0.99, n)
        thr = threshold_at_sensitivity(np.ones(n), p, 0.90)
        sens = (p >= thr).mean()
        assert sens >= 0.90 - 1e-12 and (p >= thr).sum() == n - int(np.floor(0.1 * n + 1e-9))


def test_drift_no_false_alarm_small_sample():
    rng = np.random.default_rng(3)
    feats = ["adc_median_gland", "gland_volume_ml", "p_cspca"]
    ref = pd.DataFrame({f: rng.normal(0, 1, 300) for f in feats})
    new = pd.DataFrame({f: rng.normal(0, 1, 20) for f in feats})
    rep = drift_report(ref, new, feats)
    assert (rep.level == "stable").all() and (rep.psi_null > 0).all()
