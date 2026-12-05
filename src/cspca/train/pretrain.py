"""Boucle de pré-entraînement SSL (Annexe D) : AdamW lr 1e-4, wd 0.05, cosinus, lot 4, 100 x 250 itérations."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .. import tracking
from ..data.augment import apply_spatial, sample_spatial
from ..data.dataset import PatchDataset
from ..models.network import Encoder
from ..models.ssl import MaskedReconstruction, block_mask, masked_l1
from ..utils import get_logger, write_json


def pretrain_encoder(cfg: dict, items: list[dict], out_dir: str | Path, device: str | None = None,
                     max_epochs: int | None = None, time_budget_h: float | None = None) -> Path | None:
    s, m = cfg["ssl"], cfg["model"]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"ssl.{out}", str(out / "ssl.log"))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    enc = Encoder(m["in_channels"], tuple(m["features"]), m["dropout"])
    net = MaskedReconstruction(enc, m["in_channels"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    E, I = s["epochs"], s["iters_per_epoch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E * I)
    crop_zyx = tuple(s["crop"][::-1]); block_zyx = tuple(s["block"][::-1])
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, hist = 0, []
    ck = out / "ssl_last.pt"
    if ck.exists():  # reprise
        st = torch.load(ck, map_location=dev, weights_only=True)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, hist = st["epoch"], st["hist"]
    stop = min(E, max_epochs) if max_epochs else E
    import time
    t0 = time.time()
    for ep in range(start, stop):
        dl = DataLoader(PatchDataset([{**it, "has_mask": False} for it in items], crop_zyx, I * s["batch"], seed=(3, ep)),
                        batch_size=s["batch"], num_workers=int(os.environ.get("CSPCA_WORKERS", 2)), drop_last=True)
        net.train(); tot = 0.0
        for b in dl:
            x = b["image"].to(dev)
            x, _ = apply_spatial(x, sample_spatial(x.shape[0], x.shape[2:], dev))
            mask = block_mask(x.shape, block_zyx, s["mask_ratio"], dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                loss = masked_l1(net(x, mask).float(), x, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss) / I
        hist.append({"epoch": ep + 1, "l1_masked": tot})
        log.info(f"SSL époque {ep + 1}/{E} L1(masqué)={tot:.4f}")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "hist": hist}, ck)
        write_json(hist, out / "ssl_history.json")
        tracking.log_metrics({"ssl_l1_masked": tot}, step=ep + 1)
        if time_budget_h and (time.time() - t0) / 3600 > time_budget_h and ep + 1 < stop:
            log.info("Budget de temps atteint : arrêt propre (reprise automatique au prochain lancement).")
            return None
    path = out / "encoder.pt"
    torch.save(net.encoder.state_dict(), path)   # seul l'encodeur est transféré
    return path
