"""Ablation 4 cấu hình: A Raw / B Gaussian / C Adaptive Wavelet+NLM / D Adaptive + SimCLR.
A,B huấn luyện mới; C,D tái sử dụng checkpoint Bước 6 nếu có (cùng giao thức 2 pha => chỉ khác dữ liệu/init)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.binary_dataset import make_loaders
from src.models.binary_models import build_model
from src.training.train_classifier import train_model
from src.utils.runtime import load_json, resolve, save_json, set_seed


def run_ablation(cfg: dict, ecfg: dict, max_per_split=None, init_override=None, log=print) -> tuple[pd.DataFrame, dict]:
    out_dir = resolve(ecfg["output_dir"]) / "ablation"
    s6 = resolve(ecfg["step6_dir"])
    registry, rows = {}, []
    for c in ecfg["ablation"]["configs"]:
        name, mode, init, reuse = c["name"], c["mode"], c["init"], c.get("reuse")
        res_path = None
        if reuse and (s6 / reuse / "metrics.json").exists() and not max_per_split:
            res_path = s6 / reuse
            log(f"[{name}] tái sử dụng Bước 6: {res_path}")
            res = load_json(res_path / "metrics.json")
            ckpt = res_path / "model.pt"
        else:
            if (out_dir / name / "metrics.json").exists() and not max_per_split:
                log(f"[{name}] đã có kết quả, bỏ qua huấn luyện lại")
                res = load_json(out_dir / name / "metrics.json")
            else:
                set_seed(cfg.get("seed", 42))
                loaders, frames = make_loaders(cfg, mode, max_per_split=max_per_split)
                arch = "simclr" if init == "simclr" else "supervised_resnet50"
                use_init = init_override if (init_override and init != "simclr") else init
                res = train_model(name, build_model(arch, cfg, use_init), loaders, frames, cfg, out_dir, mode, init, log=log)[name]
            ckpt = out_dir / name / "model.pt"
        registry[name] = {"ckpt": str(ckpt), "mode": mode, "tau": res["threshold"]["tau"], "init": init}
        t = res["test"]
        rows.append({"config": name, "data_mode": mode, "init": init, "tau_star": res["threshold"]["tau"],
                     "test_roc_auc": t["roc_auc"], "test_pr_auc_notumor": t["pr_auc_notumor"],
                     **{f"test_{k}": t["at_tau_star"][k] for k in ("sensitivity", "specificity", "f2", "balanced_accuracy", "mcc")},
                     "auc_ci95": res.get("test_ci95", {}).get("roc_auc")})
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ablation_summary.csv", index=False)
    save_json(registry, out_dir / "ablation_registry.json")
    save_json(df.to_dict("records"), out_dir / "ablation_summary.json")
    log("\n" + df.round(4).to_string(index=False))
    return df, registry
