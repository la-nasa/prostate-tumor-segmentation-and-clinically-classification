"""Boucle d'entraînement supervisé + mean teacher (rapport §3.7.2–3.7.3).

Une itération :
  1. un examen MASQUÉ (pool L) + un examen SANS masque (pool U) ;
  2. transformation spatiale commune, puis intensité forte -> vue de l'élève ;
  3. L_seg sur L seulement ; L_cls sur L et U ; L_zone sur L et U (pseudo-labels zonaux) ;
  4. professeur (EMA 0.99) : 4 passes avec dropout sur la vue FAIBLE de U -> p̄_t, entropie H ;
  5. L = L_sup + λ_u(t) L_cons ; SGD Nesterov ; LR polynomial ; mise à jour EMA.
Point de contrôle COMPLET à chaque époque (modèle, professeur, optimiseur, scaler, pondération,
états RNG) -> reprise exacte après coupure de session Kaggle (12 h max).
Checkpoint final utilisé (pas de sélection = aucun masque hors budget).
"""
from __future__ import annotations

import copy
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .. import tracking
from ..data.augment import apply_spatial, intensity, sample_spatial
from ..data.dataset import PatchDataset, full_volume
from ..models.network import build_model, set_mc_dropout
from ..utils import get_logger, write_json
from . import losses as L


def poly_lr(base, epoch, max_epochs, exponent=0.9):
    return base * (1 - epoch / max_epochs) ** exponent


@torch.no_grad()
def ema_update(teacher, student, decay):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(decay).add_(ps.detach(), alpha=1 - decay)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


@torch.no_grad()
def teacher_mean(teacher, x, passes):
    teacher.eval()
    set_mc_dropout(teacher, True)
    acc = 0
    for _ in range(passes):
        acc = acc + torch.sigmoid(teacher(x, heads=("seg",))["seg"].float())
    set_mc_dropout(teacher, False)
    return acc / passes


def _rng_state():
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, cfg: dict, exp: dict, labeled: list[dict], unlabeled: list[dict], out_dir: str | Path,
                 ssl_encoder: str | None = None, val_masked: list[dict] | None = None, device: str | None = None):
        self.cfg, self.exp, self.t = cfg, exp, cfg["train"]
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.log = get_logger(f"train.{self.out}", str(self.out / "train.log"))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(cfg, exp["tasks"], exp["pooling"]).to(self.device)
        if exp["ssl"] and ssl_encoder:
            sd = torch.load(ssl_encoder, map_location="cpu", weights_only=True)
            self.model.encoder.load_state_dict(sd)
            self.log.info(f"Encodeur SSL chargé : {ssl_encoder}")
        elif exp["ssl"]:
            self.log.warning("Config avec SSL mais aucun encodeur fourni : initialisation aléatoire.")
        self.semi = exp["semi"] and "seg" in exp["tasks"] and len(unlabeled) > 0
        self.teacher = copy.deepcopy(self.model).requires_grad_(False) if self.semi else None
        self.weighting = L.TaskWeighting(exp["learned_weights"], exp["fixed_weights"],
                                         tuple(self.t["task_weight_clip"])).to(self.device)
        params = list(self.model.parameters()) + [self.weighting.s]
        self.opt = torch.optim.SGD(params, lr=self.t["lr"], momentum=self.t["momentum"],
                                   nesterov=self.t["nesterov"], weight_decay=self.t["weight_decay"])
        self.amp = bool(self.t["amp"]) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.patch_zyx = tuple(cfg["data"]["patch_size"][::-1])
        self.seg_only = exp["tasks"] == ("seg",)
        self.labeled, self.unlabeled = labeled, unlabeled
        self.use_u = (not self.seg_only) and len(unlabeled) > 0
        # Lot de 2 examens dans tous les cas (§3.7.3) : si aucun pool U n'est utilisé (B1p/B4 : segmentation
        # seule ; B2 : toutes les étiquettes dans le pool L), les 2 examens viennent du pool L (D-24).
        self.bl = self.t["batch_labeled"] + (0 if self.use_u else self.t["batch_unlabeled"])
        self.val_masked = val_masked or []
        self.epoch, self.history, self.q_lesion_override = 0, [], None

    # ------------------------------------------------------------------ checkpoints
    def state(self):
        return {"epoch": self.epoch, "model": self.model.state_dict(),
                "teacher": self.teacher.state_dict() if self.teacher else None,
                "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
                "weighting": self.weighting.state_dict(), "rng": _rng_state(),
                "history": self.history, "q_lesion_override": self.q_lesion_override}

    def resume(self, path=None):
        path = Path(path or self.out / "ckpt_last.pt")
        if not path.exists():
            return False
        # weights_only=False : nos propres checkpoints contiennent les états RNG (objets NumPy).
        # Ne jamais charger ainsi un fichier d'origine inconnue.
        st = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(st["model"])
        if self.teacher and st["teacher"]:
            self.teacher.load_state_dict(st["teacher"])
        self.opt.load_state_dict(st["opt"]); self.scaler.load_state_dict(st["scaler"])
        self.weighting.load_state_dict(st["weighting"]); _set_rng_state(st["rng"])
        self.epoch, self.history = st["epoch"], st["history"]
        self.q_lesion_override = st.get("q_lesion_override")
        self.log.info(f"Reprise à l'époque {self.epoch}")
        return True

    # ------------------------------------------------------------------ filtre
    def entropy_q(self):
        t = self.t
        frac = min(1.0, self.epoch / max(1, t["rampup_epochs"]))
        q = t["entropy_q_start"] + (t["entropy_q_end"] - t["entropy_q_start"]) * frac
        q_les = max(q, self.q_lesion_override) if self.q_lesion_override else q
        return (q_les, q) if self.exp["entropy_filter"] else (1.0, 1.0)

    @torch.no_grad()
    def check_filter(self):
        """Fin de montée : si > 50 % des voxels de lésion de référence sont exclus, on relève q_lésion."""
        if not (self.semi and self.exp["entropy_filter"] and self.val_masked):
            return None
        pos = [v for v in self.val_masked if v["cspca"] == 1][:20]
        q_les, q_bg = self.entropy_q()
        shares = {}
        for cand in np.round(np.arange(q_les, 0.991, 0.01), 2):
            vals = []
            for it in pos:
                x, case, shape = full_volume(it["path"])
                p = teacher_mean(self.teacher, x.to(self.device), self.t["teacher_passes"])
                les = torch.zeros_like(p)
                z, y, w = case["lesion"].shape
                ref = torch.from_numpy(case["lesion"].astype(np.float32)).to(self.device)
                oz, oy, ox = [(a - b) // 2 for a, b in zip(p.shape[2:], (z, y, w))]
                les[0, 0, oz:oz + z, oy:oy + y, ox:ox + w] = ref
                vals.append(L.excluded_lesion_share(p, les, float(cand), q_bg))
            shares[float(cand)] = float(np.nanmean(vals)) if vals else float("nan")
            if not shares[float(cand)] > self.t["max_excluded_lesion_share"]:
                break
        chosen = max(shares)
        self.q_lesion_override = chosen if chosen > q_les else None
        res = {"epoch": self.epoch, "shares": shares, "q_lesion": chosen}
        self.log.info(f"Contrôle du filtre d'entropie : {res}")
        return res

    # ------------------------------------------------------------------ entraînement
    def fit(self, max_epochs: int | None = None, time_budget_h: float | None = None):
        t = self.t
        E, I = t["epochs"], t["iters_per_epoch"]
        start = time.time()
        stop_at = min(E, max_epochs) if max_epochs else E
        while self.epoch < stop_at:
            for g in self.opt.param_groups:
                g["lr"] = poly_lr(t["lr"], self.epoch, E)
            lam_u = t["lambda_u_max"] * L.rampup(self.epoch, t["rampup_epochs"])
            q_les, q_bg = self.entropy_q()
            it_l, it_u = self._loaders(self.epoch)
            self.model.train()
            agg = {"loss": 0.0, "seg": 0.0, "cls": 0.0, "zone": 0.0, "cons": 0.0, "grad_enc": 0.0, "mask_kept": 0.0}
            for _ in range(I):
                bl = next(it_l)
                bu = next(it_u) if it_u else None
                logs = self.step(bl, bu, lam_u, q_les, q_bg)
                for k, v in logs.items():
                    agg[k] += v / I
            self.epoch += 1
            rec = {"epoch": self.epoch, "lr": self.opt.param_groups[0]["lr"], "lambda_u": lam_u,
                   "q_lesion": q_les, "q_background": q_bg,
                   "s_seg": float(self.weighting.s[0].detach()), "s_cls": float(self.weighting.s[1].detach()), **agg}
            if self.epoch == t["rampup_epochs"]:
                rec["filter_check"] = self.check_filter()
            self.history.append(rec)
            self.log.info(" | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
                                     if k != "filter_check"))
            _atomic_save(self.state(), self.out / "ckpt_last.pt")
            write_json(self.history, self.out / "history.json")
            tracking.log_metrics({k: v for k, v in rec.items() if k not in ("epoch", "filter_check")}, step=self.epoch)
            if time_budget_h and (time.time() - start) / 3600 > time_budget_h:
                self.log.info("Budget de temps atteint : arrêt propre, reprendre avec --resume.")
                return False
        if self.epoch < E:   # arrêt par --max-epochs : entraînement incomplet → pas de modèle « final » (reprise)
            return False
        torch.save(self.model.state_dict(), self.out / "model_final.pt")
        # Le checkpoint de reprise (modèle + professeur + optimiseur, ≈ 0,4 Go en configuration complète) ne sert
        # plus une fois le modèle final écrit : supprimé pour économiser le disque (CSPCA_KEEP_CKPT=1 pour le garder).
        if os.environ.get("CSPCA_KEEP_CKPT", "0") != "1":
            (self.out / "ckpt_last.pt").unlink(missing_ok=True)
        return True

    def _loaders(self, epoch):
        """Chargeurs recréés à chaque époque avec une graine (base, époque) : reprise exacte."""
        I, nw = self.t["iters_per_epoch"], int(os.environ.get("CSPCA_WORKERS", 2))
        dl = DataLoader(PatchDataset(self.labeled, self.patch_zyx, I * self.bl, seed=(1, epoch)),
                        batch_size=self.bl, num_workers=nw, drop_last=True)
        du = (DataLoader(PatchDataset(self.unlabeled, self.patch_zyx, I * self.t["batch_unlabeled"], seed=(2, epoch)),
                         batch_size=self.t["batch_unlabeled"], num_workers=nw, drop_last=True)
              if self.use_u else None)
        return iter(dl), (iter(du) if du else None)

    def step(self, bl, bu, lam_u, q_les, q_bg):
        dev, exp = self.device, self.exp
        nl = bl["image"].shape[0]
        imgs = [bl["image"]] + ([bu["image"]] if bu else [])
        x = torch.cat(imgs).to(dev, non_blocking=True)
        les = torch.cat([bl["lesion"]] + ([torch.zeros_like(bu["lesion"])] if bu else [])).to(dev)
        zon = torch.cat([bl["zones"]] + ([bu["zones"]] if bu else [])).to(dev)
        y = torch.cat([bl["cspca"]] + ([bu["cspca"]] if bu else [])).to(dev)
        cls_ok = torch.ones_like(y, dtype=torch.bool)
        if exp["cls_labels_restricted"] and bu:
            cls_ok[nl:] = False
        params = sample_spatial(x.shape[0], x.shape[2:], dev)
        x_sp, (les_sp, zon_sp) = apply_spatial(x, params, [les, zon])
        x_s = intensity(x_sp, strong=True)
        logs = {}
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=self.amp):
            out = self.model(x_s)
            l_seg = L.seg_loss(out["seg"][:nl], les_sp[:nl], self.t["focal_gamma"]) if "seg" in out else torch.zeros((), device=dev)
            l_cls = (L.focal_bce(out["cls"][cls_ok], y[cls_ok], self.t["focal_gamma"])
                     if "cls" in out else torch.zeros((), device=dev))
            if "seg" in out and "cls" in out:
                loss = self.weighting(l_seg, l_cls)
            else:
                loss = l_seg + l_cls
            l_zone = L.zone_loss(out["zone"], zon_sp) if "zone" in out else torch.zeros((), device=dev)
            loss = loss + self.t["lambda_zone"] * l_zone
            l_cons = torch.zeros((), device=dev)
            if self.semi and bu is not None:
                p_t = teacher_mean(self.teacher, intensity(x_sp[nl:], strong=False), self.t["teacher_passes"])
                m, _ = L.entropy_filter_mask(p_t, q_les, q_bg)
                p_s = torch.sigmoid(out["seg"][nl:].float())
                l_cons = L.consistency_loss(p_s, p_t, m)
                loss = loss + lam_u * l_cons
                logs["mask_kept"] = float(m.mean())
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.model.encoder.parameters(), 1e9)  # mesure seule
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 12.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.weighting.clamp_()
        if self.teacher is not None:
            ema_update(self.teacher, self.model, self.t["ema_decay"])
        logs.update({k: float(v.detach()) for k, v in (("loss", loss), ("seg", l_seg), ("cls", l_cls), ("zone", l_zone),
                                                        ("cons", l_cons), ("grad_enc", gn))})
        return logs
