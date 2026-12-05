"""Tests d'intégration sur le mini-dataset synthétique (lancer d'abord scripts/run_smoke.sh)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cspca.config import load_config
from cspca.pipeline import fold_pools, load_tables
from cspca.train.experiments import get_experiment
from cspca.train.trainer import Trainer
from cspca.utils import seed_everything

CFG = ROOT / "configs" / "smoke.yaml"
pytestmark = pytest.mark.skipif(not (ROOT / "work_smoke" / "splits.csv").exists(), reason="lancer run_smoke.sh d'abord")


def _trainer(out):
    cfg = load_config(CFG)
    _, splits = load_tables(cfg)
    pools = fold_pools(cfg, splits, 0, 0.2)
    seed_everything(0)
    return Trainer(cfg, get_experiment("P"), pools["labeled"], pools["unlabeled"], out, None, pools["val_masked"], "cpu")


def test_resume_is_exact(tmp_path, monkeypatch):
    monkeypatch.setenv("CSPCA_WORKERS", "0")
    a = _trainer(tmp_path / "a"); a.fit()
    b = _trainer(tmp_path / "b"); b.fit(max_epochs=2)
    c = _trainer(tmp_path / "b"); assert c.resume(); c.fit()
    sa, sc = a.model.state_dict(), c.model.state_dict()
    assert all(torch.allclose(sa[k].float(), sc[k].float(), atol=1e-5) for k in sa)


def test_labeled_pool_respects_budget():
    cfg = load_config(CFG)
    _, splits = load_tables(cfg)
    p = fold_pools(cfg, splits, 0, 0.2)
    ids_l = {i["case_id"] for i in p["labeled"]}
    assert ids_l.isdisjoint({i["case_id"] for i in p["unlabeled"]})
    assert ids_l.isdisjoint({i["case_id"] for i in p["test"]})
    assert all(i["has_mask"] for i in p["labeled"])
