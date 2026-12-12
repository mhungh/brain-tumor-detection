"""Bước 6: huấn luyện toàn bộ mô hình tham chiếu + SimCLR (LP & Partial FT) trên cùng 1 split."""
from __future__ import annotations

from pathlib import Path

from src.data.binary_dataset import make_loaders
from src.models.binary_models import build_model
from src.training.train_classifier import run_majority, train_model
from src.utils.runtime import resolve, save_json, set_seed


def run_stage4(cfg: dict, only: list[str] | None = None, max_per_split: int | None = None,
               init_override: str | None = None, log=print) -> dict:
    set_seed(cfg.get("seed", 42))
    out_dir = resolve(cfg["paths"]["output_dir"])
    mode = cfg["data"]["mode"]
    loaders, frames = make_loaders(cfg, mode, max_per_split=max_per_split)
    log("Phân bố: " + ", ".join(f"{s}={len(f)} (notumor={int((f.label==0).sum())}, tumor={int((f.label==1).sum())})"
                                for s, f in frames.items()))
    want = lambda n: only is None or n in only
    M = cfg["models"]
    results = {}
    if M.get("majority", {}).get("enabled", True) and want("majority"):
        results.update(run_majority(frames, cfg, out_dir, mode, log))
    if M.get("custom_cnn", {}).get("enabled", True) and want("custom_cnn"):
        set_seed(cfg.get("seed", 42))
        results.update(train_model("custom_cnn", build_model("custom_cnn", cfg), loaders, frames, cfg, out_dir, mode, "random", log=log))
    if M.get("supervised_resnet50", {}).get("enabled", True) and want("supervised_resnet50"):
        set_seed(cfg.get("seed", 42))
        init = init_override or M["supervised_resnet50"].get("init", "imagenet")
        results.update(train_model("supervised_resnet50", build_model("supervised_resnet50", cfg, init), loaders, frames,
                                   cfg, out_dir, mode, init, log=log))
    if M.get("simclr", {}).get("enabled", True) and (want("simclr_partial_ft") or want("simclr_linear_probe")):
        set_seed(cfg.get("seed", 42))
        results.update(train_model("simclr_partial_ft", build_model("simclr_partial_ft", cfg, "simclr"), loaders, frames,
                                   cfg, out_dir, mode, "simclr", snapshot_lp_as="simclr_linear_probe", log=log))
    summary = {k: _row(v) for k, v in results.items()}
    prev = resolve(Path(cfg["paths"]["output_dir"]) / "step6_results.json")
    if prev.exists() and only:
        from src.utils.runtime import load_json
        summary = {**load_json(prev), **summary}
    save_json(summary, prev)
    return results


def _row(r: dict) -> dict:
    t, v = r["test"], r["val"]
    return {"data_mode": r.get("data_mode"), "init": r.get("init"), "tau_star": r["threshold"]["tau"],
            "tau_status": r["threshold"]["status"], "n_train": r.get("n_train"),
            "val_roc_auc": v["roc_auc"], "val_sens": v["at_tau_star"]["sensitivity"], "val_spec": v["at_tau_star"]["specificity"],
            "test_roc_auc": t["roc_auc"], "test_pr_auc_tumor": t["pr_auc_tumor"], "test_pr_auc_notumor": t["pr_auc_notumor"],
            **{f"test_{k}": t["at_tau_star"][k] for k in ("sensitivity", "specificity", "precision", "npv", "f1", "f2",
                                                       "balanced_accuracy", "mcc")},
            "test_confusion": t["at_tau_star"]["confusion_matrix"], "test_ci95": r.get("test_ci95"),
            "train_time_s": r.get("train_time_s"), "trainable_params": r.get("trainable_params_last_phase")}
