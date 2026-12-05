"""Tests unitaires : chaque test vérifie une propriété énoncée dans le rapport."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cspca.config import load_config
from cspca.data import labels as LB
from cspca.data import splits as SP
from cspca.data.augment import apply_spatial, intensity, sample_spatial
from cspca.eval import metrics as M
from cspca.models.network import MultiTaskNet, set_mc_dropout
from cspca.models.ssl import block_mask
from cspca.train import losses as L
from cspca.uncertainty import core as U
from cspca.xai.explain import road_impute


def test_cspca_rule_keeps_pooch25_lesions():
    m = np.array([0, 1, 2, 3, 5])
    assert LB.cspca_binary(m, "original").tolist() == [0, 0, 1, 1, 1]
    assert LB.cspca_binary(np.array([0, 1]), "pooch25").tolist() == [0, 1]
    # la règle unique label>=2 effacerait la lésion Pooch25 :
    assert LB.cspca_binary(np.array([0, 1]), "original").sum() == 0


def _fake_cases(n_pat=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pat):
        pid = f"{i:05d}"; c = ["RUMC", "PCNN", "ZGT"][i % 3]
        for s in range(1 + (i % 25 == 0)):
            rows.append({"patient_id": pid, "study_id": f"{i * 10 + s:07d}", "case_csPCa": "YES" if rng.random() < 0.28 else "NO",
                         "center": c, "mri_date": f"201{s}-01-01", "histopath_type": "SysBx" if rng.random() < .6 else np.nan})
    df = pd.DataFrame(rows)
    df["case_id"] = df.patient_id + "_" + df.study_id
    df["cspca"] = df.case_csPCa.eq("YES").astype(int)
    df["mri_date"] = pd.to_datetime(df.mri_date)
    df["histology_verified"] = (df.cspca.eq(1) | df.histopath_type.notna()).astype(int)
    df["mask_source"] = "original"
    return LB.add_index_flag(df)


def test_index_one_per_patient_and_alt_index():
    df = _fake_cases()
    assert df.groupby("patient_id").is_index.sum().eq(1).all()
    assert df.groupby("patient_id").alt_index.sum().eq(1).all()


def test_splits_no_leak_nested_and_balanced():
    cfg = load_config()
    df = _fake_cases(600)
    sp = SP.make_splits(df, cfg)
    SP.check_no_leak(sp)
    tr = sp[(sp.fold == 0) & (sp.subset == "train")]
    prev = None
    for f in (0.05, 0.10, 0.20, 0.50):
        m = SP.has_mask(tr, f)
        assert abs(m.mean() - f) < 0.03
        assert abs(tr[m].cspca.mean() - tr.cspca.mean()) < 0.08      # ~même proportion de positifs
        if prev is not None:
            assert (m | ~prev).all() and (prev <= m).all()            # emboîtement 5 % ⊂ 10 % ⊂ ...
        prev = m
    assert sp[sp.subset == "calib"].shape[0] > 0


def test_network_shapes_gate_and_mc_dropout():
    net = MultiTaskNet(features=(8, 16, 32, 48, 64))
    x = torch.randn(2, 3, 8, 48, 48)
    out = net(x)
    assert out["seg"].shape == (2, 1, 8, 48, 48) and out["zone"].shape == (2, 3, 8, 48, 48) and out["cls"].shape == (2,)
    assert ((out["gamma"] >= 0) & (out["gamma"] <= 1)).all()
    net.eval(); a = net(x)["cls"]; b = net(x)["cls"]
    assert torch.allclose(a, b)                     # eval : déterministe
    set_mc_dropout(net, True); c = net(x)["cls"]; d = net(x)["cls"]
    assert not torch.allclose(c, d)                 # MC dropout : stochastique


def test_gate_reduces_to_global_pooling_when_no_lesion():
    from cspca.models.network import GatedPoolingHead
    h = GatedPoolingHead(4)
    F_ = torch.randn(1, 4, 2, 3, 3)
    _, info = h(F_, torch.full((1, 1, 4, 12, 12), -30.0))
    assert info["gamma"].item() < 1e-6


def test_task_weighting_clip():
    w = L.TaskWeighting()
    with torch.no_grad():
        w.s.fill_(10)
    w.clamp_()
    assert w.s.max().item() == 2.0
    assert 0.06 < 0.5 * math.exp(-2) < 0.07 and 3.6 < 0.5 * math.exp(2) < 3.7


def test_entropy_filter_is_classwise():
    p = torch.full((1, 1, 1, 10, 10), 0.02)
    p[..., :2, :] = 0.6                              # 20 voxels « lésion » très incertains
    m, H = L.entropy_filter_mask(p, 0.5, 0.5)
    les = p >= 0.5
    assert m[les].sum() > 0                          # des voxels lésion sont gardés malgré une entropie élevée


def test_augment_keeps_alignment():
    x = torch.zeros(1, 1, 4, 32, 32); x[..., 10:20, 5:12] = 1
    m = (x > 0).long()
    prm = sample_spatial(1, x.shape[2:], "cpu", p_rot=1, p_scale=1, p_flip=1, p_elastic=0)
    xs, (ms,) = apply_spatial(x, prm, [m])
    assert ((xs > 0.5) == (ms > 0)).float().mean() > 0.97
    assert intensity(xs, True).shape == xs.shape


def test_ssl_mask_ratio():
    m = block_mask((2, 3, 16, 96, 96), (2, 8, 8), 0.6)
    assert abs(m.mean().item() - 0.6) < 0.02


def test_temperature_and_calibration():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    true_logit = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 1.5, 2000)
    over = np.repeat((3 * true_logit)[:, None], 3, 1)        # modèle sur-confiant (logits x3)
    T = U.fit_temperature(over, y)
    assert 2.0 < T < 4.5
    c = U.calibration_metrics(U.summarize_passes(over, T)["p"], y)
    assert 0.7 < c["slope"] < 1.3


def test_mondrian_conformal_coverage():
    rng = np.random.default_rng(1)
    def draw(n):
        y = (rng.random(n) < 0.28).astype(int)
        p = U.sigmoid(np.where(y, 1.0, -1.0) + rng.normal(0, 1.2, n))
        return p, y
    pc, yc = draw(3000); pt, yt = draw(20000)
    thr = U.mondrian_thresholds(pc, yc, 0.10)
    rep = U.conformal_report(pt, yt, thr)
    assert rep["coverage_class0"] > 0.88 and rep["coverage_class1"] > 0.88
    assert thr["k_1"] == math.ceil((thr["n_1"] + 1) * 0.9)


def test_k_equals_32_for_34_positives():
    assert math.ceil((34 + 1) * 0.9) == 32


def test_referral_beats_random_when_uncertainty_informative():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 800)
    hard = rng.random(800) < 0.2
    p = np.where(hard, rng.random(800), np.clip(y * 0.8 + 0.1 + rng.normal(0, .05, 800), 0, 1))
    u = U.bin_entropy(p) + hard * 1.0
    r = U.referral_gain(y, p, u, 0.10, 200)
    assert r["stat"] > 0


def test_delong_and_holm():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    p1 = y + rng.normal(0, 0.8, 500); p2 = y + rng.normal(0, 1.5, 500)
    d = M.delong_paired(y, p1, p2)
    assert d["diff"] > 0 and d["p_one_sided"] < 0.05
    h = M.holm({"a": 0.001, "b": 0.02, "c": 0.04}, 0.05)
    assert h["a"]["reject"] and h["b"]["reject"] and h["c"]["reject"]
    h = M.holm({"a": 0.001, "b": 0.03, "c": 0.04}, 0.05)
    assert h["a"]["reject"] and not h["b"]["reject"] and not h["c"]["reject"]


def test_power_numbers_match_report():
    d = M.detectable_mean_diff(0.20, 419)
    assert abs(d["half_width_95"] - 0.019) < 0.002 and abs(d["detectable"] - 0.034) < 0.002
    lo, hi = M.detectable_auc_diff(r=0.7), M.detectable_auc_diff(r=0.5)
    assert 0.035 < lo < hi < 0.055
    assert abs(1 - 0.95 ** 6 - 0.26) < 0.01          # 26 % sans correction


def test_dice_hd95():
    a = np.zeros((4, 20, 20), bool); a[1:3, 5:10, 5:10] = True
    assert M.dice(a, a) == 1.0 and M.hd95(a, a) == 0.0
    assert M.dice(np.zeros_like(a), a) == 0.0


def test_road_impute_smooth_region():
    v = np.tile(np.linspace(0, 1, 16), (4, 16, 1))
    rem = np.zeros_like(v, bool); rem[1:3, 6:10, 6:10] = True
    out = road_impute(v, rem, noise_sd=0.0)
    assert np.abs(out - v)[rem].max() < 0.05
