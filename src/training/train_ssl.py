"""Noise-Invariant SimCLR SSL pretraining trainer."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import SimCLRPairDataset
from src.models.simclr import NTXentLoss, SimCLRResNet50
from src.utils.io import save_json


def train_simclr_ssl(
    train_df: pd.DataFrame,
    ssl_cfg: Dict,
    out_dir: str | Path,
    image_size: int = 224,
    num_workers: int = 2,
    seed: int = 42,
) -> Dict:
    """Pretrain SimCLRResNet50 with Noise-Asymmetric Medical-Safe Positive Pairs."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(ssl_cfg.get("amp", True)) and device.type == "cuda"

    ds = SimCLRPairDataset(
        train_df,
        img_col="proc_path",
        ssl_cfg=ssl_cfg,
        target_size=image_size,
        seed=seed,
    )
    batch_size = int(ssl_cfg.get("batch_size", 64))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = SimCLRResNet50(
        imagenet_init=bool(ssl_cfg.get("imagenet_init", True)),
        hidden_dim=int(ssl_cfg.get("hidden_dim", 512)),
        projection_dim=int(ssl_cfg.get("projection_dim", 128)),
    ).to(device)

    criterion = NTXentLoss(temperature=float(ssl_cfg.get("temperature", 0.2)))
    epochs = int(ssl_cfg.get("epochs", 20))
    lr = float(ssl_cfg.get("lr", 3e-4))
    wd = float(ssl_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    warmup_epochs = min(2, max(1, epochs // 10))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "simclr_resnet50_best.pt"
    last_ckpt = ckpt_dir / "simclr_resnet50_last.pt"

    history = []
    best_loss = float("inf")
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        ep_t0 = time.time()
        pbar = tqdm(loader, desc=f"SimCLR Epoch {epoch}/{epochs}", leave=False)
        for v1, v2 in pbar:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, z1 = model(v1)
                _, z2 = model(v2)
                loss = criterion(z1, z2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{total_loss / steps:.4f}")

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        ep_sec = time.time() - ep_t0
        cur_lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "nt_xent_loss": round(avg_loss, 5), "lr": cur_lr, "sec": round(ep_sec, 1)})
        print(f"[SimCLR] Epoch {epoch:02d}/{epochs} | NT-Xent Loss: {avg_loss:.4f} | lr={cur_lr:.2e} | {ep_sec:.1f}s")

        payload = {
            "epoch": epoch,
            "encoder_state_dict": model.encoder.state_dict(),
            "projector_state_dict": model.projector.state_dict(),
            "nt_xent_loss": avg_loss,
            "config": ssl_cfg,
        }
        torch.save(payload, last_ckpt)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(payload, best_ckpt)

    summary = {
        "device": str(device),
        "amp": use_amp,
        "epochs": epochs,
        "batch_size": batch_size,
        "num_train_images": int(len(train_df)),
        "best_nt_xent_loss": round(best_loss, 5),
        "total_time_sec": round(time.time() - t0, 1),
        "best_checkpoint": str(best_ckpt),
        "history": history,
    }
    save_json(summary, out_path / "ssl_history.json")
    return summary
