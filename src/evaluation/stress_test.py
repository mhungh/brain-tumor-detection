"""Noise Stress-Test (Stage 5): tiêm nhiễu lên ảnh raw -> chạy lại Stage 2 theo từng mô hình -> đo độ bền.
τ* của mỗi mô hình được CỐ ĐỊNH từ Val sạch (không tinh chỉnh lại theo nhiễu)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.binary_dataset import CacheResolver, load_manifest, read_gray, to_model_tensor
from src.evaluation.metrics import ranking_metrics, threshold_metrics
from src.evaluation.noise_injection import add_noise
from src.preprocessing.stage2_reference import get_preprocess_fn
from src.training.train_classifier import load_classifier
from src.utils.runtime import get_device, resolve, save_json


@torch.no_grad()
def infer_arrays(model, arrays_u8, cfg, device, bs=64) -> np.ndarray:
    out = []
    for i in range(0, len(arrays_u8), bs):
        x = torch.stack([to_model_tensor(a, cfg) for a in arrays_u8[i:i + bs]]).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(x).float()).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def run_stress_test(cfg: dict, ecfg: dict, registry: dict, log=print) -> pd.DataFrame:
    device = get_device()
    sc = ecfg["stress_test"]
    df = load_manifest(cfg)
    df = df[df["split"] == "test"].reset_index(drop=True)
    if sc.get("max_images"):
        df = df.sample(min(len(df), sc["max_images"]), random_state=0).reset_index(drop=True)
    y = df["label"].values
    size = cfg["data"]["image_size"]
    src_paths = CacheResolver(cfg["paths"]["cache_root"], sc.get("source_mode", "raw"), cfg.get("cache_path_template")).resolve_df(df)
    raws = [read_gray(p, size).astype(np.float32) / 255.0 for p in src_paths]
    pre = get_preprocess_fn(ecfg.get("preprocess_fn"))
    names = [n for n in sc["models"] if n in registry]
    models = {n: load_classifier(registry[n]["ckpt"], device) for n in names}
    modes = sorted({registry[n]["mode"] for n in names})
    conds = [(c["type"], lv) for c in sc["conditions"] for lv in c["levels"]]
    rows = []
    # mốc "cached": ảnh cache sạch của Bước 4 (kiểm tra độ lệch giữa pipeline tham chiếu và pipeline cache)
    for n in names:
        mode = registry[n]["mode"]
        paths = CacheResolver(cfg["paths"]["cache_root"], mode, cfg.get("cache_path_template")).resolve_df(df)
        p = infer_arrays(models[n][0], [read_gray(q, size) for q in paths], cfg, device)
        tau = registry[n]["tau"]
        rows.append({"model": n, "noise": "cached_clean", "level": 0, **ranking_metrics(y, p),
                     **{k: v for k, v in threshold_metrics(y, p, tau).items() if k in ("sensitivity", "specificity", "f2", "balanced_accuracy")}})
    for kind, lv in conds:
        t0 = time.time()
        noisy = [add_noise(im, kind, lv, seed=i) for i, im in enumerate(raws)]
        sig = None
        for mode in modes:
            outs = [pre(im, mode) for im in noisy]
            arr = [o["I5"] for o in outs]
            if mode == "adaptive_rician":
                sig = float(np.mean([o["sigma_hat"] for o in outs])) if "sigma_hat" in outs[0] else None
            for n in names:
                if registry[n]["mode"] != mode:
                    continue
                p = infer_arrays(models[n][0], arr, cfg, device)
                tm = threshold_metrics(y, p, registry[n]["tau"])
                rows.append({"model": n, "noise": kind, "level": lv, "mean_sigma_hat": sig, **ranking_metrics(y, p),
                             **{k: tm[k] for k in ("sensitivity", "specificity", "f2", "balanced_accuracy")}})
        log(f"  stress {kind}={lv} xong ({time.time()-t0:.0f}s)")
    res = pd.DataFrame(rows)
    out = resolve(ecfg["output_dir"]) / "stress_test"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "stress_test_results.csv", index=False)
    save_json(res.to_dict("records"), out / "stress_test_results.json")
    plot_stress(res, out)
    return res


def plot_stress(res: pd.DataFrame, out: Path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = [k for k in res.noise.unique() if k not in ("clean", "cached_clean")]
    clean = res[res.noise == "clean"]
    fig, axes = plt.subplots(2, len(kinds), figsize=(4.2 * len(kinds), 7), squeeze=False)
    for j, k in enumerate(kinds):
        for i, (metric, lab) in enumerate((("roc_auc", "ROC-AUC"), ("sensitivity", "Sensitivity @τ*"))):
            ax = axes[i, j]
            for m, g in res[res.noise == k].groupby("model"):
                g = g.sort_values("level")
                c0 = clean[clean.model == m]
                xs = [0] + list(g.level) if len(c0) else list(g.level)
                ys = ([float(c0[metric].iloc[0])] if len(c0) else []) + list(g[metric])
                ax.plot(xs, ys, marker="o", label=m)
            ax.set_title(f"{k}"); ax.set_ylabel(lab); ax.set_xlabel("mức nhiễu"); ax.grid(alpha=.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    plt.tight_layout(); fig.savefig(out / "stress_test_curves.png", dpi=130); plt.close(fig)
