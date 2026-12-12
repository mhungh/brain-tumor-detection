"""Label efficiency: huấn luyện với 10/25/50/100% nhãn train (phân tầng), so Supervised ResNet50 vs SimCLR Partial FT.
Val/Test giữ nguyên; τ* luôn tune lại trên Val đầy đủ."""
from __future__ import annotations

import pandas as pd

from src.data.binary_dataset import load_manifest, make_loaders
from src.models.binary_models import build_model
from src.training.train_classifier import train_model
from src.utils.runtime import load_json, resolve, save_json, set_seed


def run_label_efficiency(cfg: dict, ecfg: dict, max_per_split=None, init_override=None, log=print) -> pd.DataFrame:
    lc = ecfg["label_efficiency"]
    out_dir = resolve(ecfg["output_dir"]) / "label_efficiency"
    s6 = resolve(ecfg["step6_dir"])
    manifest = load_manifest(cfg)
    rows = []
    for method in lc["methods"]:
        for frac in lc["fractions"]:
            for seed in lc["seeds"]:
                tag = f"{method}_f{int(frac*100):03d}_s{seed}"
                full = resolve(s6) / method / "metrics.json"
                if frac >= 1.0 and full.exists() and not max_per_split and seed == cfg.get("seed", 42):
                    res = load_json(full); log(f"[{tag}] dùng kết quả Bước 6")
                elif (out_dir / tag / "metrics.json").exists() and not max_per_split:
                    res = load_json(out_dir / tag / "metrics.json")
                else:
                    set_seed(seed)
                    loaders, frames = make_loaders(cfg, lc.get("mode", "adaptive_rician"), train_fraction=frac, seed=seed,
                                                   max_per_split=max_per_split, df=manifest)
                    init = "simclr" if method.startswith("simclr") else (init_override or "imagenet")
                    res = train_model(tag, build_model(method, cfg, init), loaders, frames, cfg, out_dir,
                                      lc.get("mode", "adaptive_rician"), init, log=log)[tag]
                t = res["test"]
                rows.append({"method": method, "fraction": frac, "seed": seed, "n_train": res.get("n_train"),
                             "test_roc_auc": t["roc_auc"], "test_pr_auc_notumor": t["pr_auc_notumor"],
                             **{f"test_{k}": t["at_tau_star"][k] for k in ("sensitivity", "specificity", "f2", "balanced_accuracy")}})
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "label_efficiency.csv", index=False)
    save_json(df.to_dict("records"), out_dir / "label_efficiency.json")
    _plot(df, out_dir)
    return df


def _plot(df, out_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (m, lab) in zip(axes, (("test_roc_auc", "ROC-AUC"), ("test_specificity", "Specificity @τ*"), ("test_balanced_accuracy", "Balanced Acc"))):
        for meth, g in df.groupby("method"):
            a = g.groupby("fraction")[m].agg(["mean", "std"]).fillna(0)
            ax.errorbar(a.index * 100, a["mean"], yerr=a["std"], marker="o", capsize=3, label=meth)
        ax.set_xlabel("% nhãn train"); ax.set_ylabel(lab); ax.grid(alpha=.3); ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"])
    axes[0].legend(fontsize=8)
    plt.tight_layout(); fig.savefig(out_dir / "label_efficiency.png", dpi=130); plt.close(fig)
