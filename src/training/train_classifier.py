"""Engine huấn luyện Stage 4: Linear Probing (4A) -> Partial Fine-tuning (4B) + Weighted BCE/Focal
+ early stopping + tối ưu ngưỡng τ* trên Val + đánh giá Test (kèm bootstrap CI)."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import bootstrap_ci, full_report, ranking_metrics, tune_threshold
from src.models.binary_models import BinaryResNet50, CustomCNN, MajorityClassifier, count_params
from src.training.binary_losses import build_loss
from src.utils.runtime import get_device, save_json


@torch.no_grad()
def predict(model, loader, device, amp=True, criterion=None):
    model.eval()
    probs, labels, losses = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logit = model(x).float()
        if criterion is not None:
            losses.append(criterion(logit, y).item() * len(y))
        probs.append(torch.sigmoid(logit).cpu()); labels.append(y.cpu())
    p, y = torch.cat(probs).numpy().astype(np.float64), torch.cat(labels).numpy().astype(int)
    return p, y, (sum(losses) / len(y) if losses else float("nan"))


def _monitor_value(name, val_loss, rm):
    return {"val_loss": -val_loss, "val_roc_auc": rm["roc_auc"], "val_pr_auc_notumor": rm["pr_auc_notumor"]}[name]


def run_phase(model, loaders, criterion, phase: dict, tcfg: dict, device, log=print) -> list[dict]:
    if isinstance(model, BinaryResNet50):
        model.set_trainable(phase.get("trainable", []))
    groups = model.param_groups(phase["lr"])
    opt = torch.optim.AdamW(groups, weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    epochs = int(phase["epochs"])
    steps = max(1, epochs * len(loaders["train"]))
    warm = max(1, len(loaders["train"]))  # warmup 1 epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad, hist = -float("inf"), None, 0, []
    tr, tot = count_params(model)
    log(f"  [{phase['name']}] epochs={epochs} trainable={tr:,}/{tot:,} lr={ {g.get('name','all'): g['lr'] for g in groups} }")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train_mode()
        run_loss, n = 0.0, 0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = criterion(model(x).float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss NaN/Inf tại epoch {ep}")
            scaler.scale(loss).backward()
            if tcfg.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], float(tcfg["grad_clip"]))
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item() * len(y); n += len(y)
        pv, yv, vloss = predict(model, loaders["val"], device, use_amp, criterion)
        rm = ranking_metrics(yv, pv)
        mon = _monitor_value(tcfg.get("monitor", "val_roc_auc"), vloss, rm)
        rec = {"phase": phase["name"], "epoch": ep, "train_loss": run_loss / max(n, 1), "val_loss": vloss,
               "val_roc_auc": rm["roc_auc"], "val_pr_auc_notumor": rm["pr_auc_notumor"], "time_s": time.time() - t0}
        hist.append(rec)
        improved = (mon > best) or (best_state is None)
        if improved:
            best, bad = mon, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"    ep{ep:02d} train_loss={rec['train_loss']:.4f} val_loss={vloss:.4f} "
            f"val_auc={rm['roc_auc']:.4f} val_prauc_notumor={rm['pr_auc_notumor']:.4f} {'*' if improved else ''} ({rec['time_s']:.0f}s)")
        if bad >= int(tcfg.get("patience", 5)):
            log(f"    early stop tại epoch {ep}")
            break
    model.load_state_dict(best_state)
    return hist


def finalize(name, model, loaders, frames, cfg, out_dir: Path, meta: dict, device, log=print) -> dict:
    amp = bool(cfg["training"].get("amp", True))
    pv, yv, _ = predict(model, loaders["val"], device, amp)
    pt, yt, _ = predict(model, loaders["test"], device, amp)
    return _report_and_save(name, pv, yv, pt, yt, frames, cfg, out_dir, meta, model, log)


def _report_and_save(name, pv, yv, pt, yt, frames, cfg, out_dir, meta, model, log):
    th = cfg["threshold"]
    thr = tune_threshold(yv, pv, th.get("min_sensitivity", 0.95), th.get("objective", "specificity"))
    tau = thr["tau"]
    res = {"model": name, "threshold": thr, "val": full_report(yv, pv, tau), "test": full_report(yt, pt, tau),
           "test_ci95": bootstrap_ci(yt, pt, tau, int(cfg.get("evaluation", {}).get("bootstrap", 1000))), **meta}
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    for split, p, y in (("val", pv, yv), ("test", pt, yt)):
        f = frames[split]
        pd.DataFrame({"cache_path": f["cache_path"], "src_path": f["src_path"], "label": y, "prob_tumor": p,
                      "pred": (p >= tau).astype(int)}).to_csv(d / f"preds_{split}.csv", index=False)
    if model is not None:
        torch.save({"state_dict": model.state_dict(), "arch": "custom_cnn" if isinstance(model, CustomCNN) else "resnet50",
                    "tau": tau, "data_mode": meta.get("data_mode"), "image_size": cfg["data"]["image_size"],
                    "normalize": cfg["data"]["normalize"], "name": name}, d / "model.pt")
    save_json(res, d / "metrics.json")
    t = res["test"]["at_tau_star"]
    log(f"  => {name}: τ*={tau:.4f} ({thr['status']}) | TEST AUC={res['test']['roc_auc']:.4f} "
        f"Sens={t['sensitivity']:.4f} Spec={t['specificity']:.4f} F2={t['f2']:.4f} BalAcc={t['balanced_accuracy']:.4f}")
    return res


def load_classifier(ckpt_path, device=None):
    device = device or get_device()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = CustomCNN() if ck["arch"] == "custom_cnn" else BinaryResNet50(init="random")
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def phase_plan(name: str, cfg: dict) -> list[dict]:
    ph = cfg["phases"]
    if name == "custom_cnn":
        m = cfg["models"]["custom_cnn"]
        return [{"name": "full_train", "epochs": m["epochs"], "lr": {"all": float(m["lr"])}}]
    lp = {"name": "4A_linear_probe", "epochs": ph["linear_probe"]["epochs"], "trainable": [],
          "lr": {k: float(v) for k, v in ph["linear_probe"]["lr"].items()}}
    ft = {"name": "4B_partial_finetune", "epochs": ph["partial_finetune"]["epochs"],
          "trainable": ph["partial_finetune"]["trainable"], "lr": {k: float(v) for k, v in ph["partial_finetune"]["lr"].items()}}
    if name == "simclr_linear_probe":
        return [lp]
    return [lp, ft]


def train_model(name: str, model, loaders, frames, cfg, out_dir, data_mode: str, init: str,
                snapshot_lp_as: str | None = None, log=print) -> dict:
    """Chạy toàn bộ kế hoạch pha cho 1 mô hình. Nếu snapshot_lp_as != None: lưu kết quả sau pha 4A
    dưới tên đó (vd: simclr_linear_probe) rồi tiếp tục 4B."""
    device = get_device()
    model = model.to(device)
    criterion, loss_info = build_loss(cfg["loss"], frames["train"]["label"].values, device)
    log(f"[{name}] mode={data_mode} init={init} loss={loss_info} n_train={len(frames['train'])}")
    meta = {"data_mode": data_mode, "init": init, "loss": loss_info, "n_train": len(frames["train"]),
            "load_report": getattr(model, "load_report", None)}
    results, hist, t0 = {}, [], time.time()
    for ph in phase_plan(name, cfg):
        hist += run_phase(model, loaders, criterion, ph, cfg["training"], device, log)
        if snapshot_lp_as and ph["name"] == "4A_linear_probe":
            tr, tot = count_params(model)
            results[snapshot_lp_as] = finalize(snapshot_lp_as, model, loaders, frames, cfg, out_dir,
                                               {**meta, "history": copy.deepcopy(hist), "train_time_s": time.time() - t0,
                                                "trainable_params_last_phase": tr, "total_params": tot}, device, log)
    tr, tot = count_params(model)
    results[name] = finalize(name, model, loaders, frames, cfg, out_dir,
                             {**meta, "history": hist, "train_time_s": time.time() - t0,
                              "trainable_params_last_phase": tr, "total_params": tot}, device, log)
    return results


def run_majority(frames, cfg, out_dir, data_mode, log=print) -> dict:
    m = MajorityClassifier().fit(frames["train"]["label"].values)
    pv = m.predict_proba(len(frames["val"])); pt = m.predict_proba(len(frames["test"]))
    return {"majority": _report_and_save("majority", pv, frames["val"]["label"].values, pt, frames["test"]["label"].values,
                                         frames, cfg, out_dir, {"data_mode": data_mode, "init": "none", "prior_tumor": m.prior},
                                         None, log)}
