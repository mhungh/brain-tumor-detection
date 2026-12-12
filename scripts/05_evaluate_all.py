"""Step 7 (Stage 5): Ablation, Noise Stress-Test, ROC/PR Curves, Grad-CAM Gallery & Label Efficiency.

Merged best features:
  - 100% compatible with configs/base.yaml, configs/preprocess.yaml, configs/train_binary.yaml,
    MRIProcessor, run_noise_stress_test, and generate_gradcam_gallery
  - CLI controls: --only, --smoke, --max-test, --fractions, --subset-epochs, --force
  - Fixed pandas 3.x stratified sampling bug (replaces groupby().apply())
  - Reuses cached eval_{tag}.json for Label Efficiency (unless --force is set)
  - Persistent timestamped logging to artifacts/benchmark_log.txt
  - Incremental summary merge into artifacts/step7_results.json

Examples:
  python scripts/05_evaluate_all.py
  python scripts/05_evaluate_all.py --smoke
  python scripts/05_evaluate_all.py --only ablation roc_pr
  python scripts/05_evaluate_all.py --only stress gradcam --max-test 64
  python scripts/05_evaluate_all.py --only label_eff --fractions 0.10 0.25 0.50 1.00
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.stress_test import generate_gradcam_gallery, run_noise_stress_test
from src.preprocessing.pipeline import MRIProcessor
from src.training.train_classifier import train_single_classifier
from src.utils.io import load_yaml, save_json
from src.utils.seed import set_seed

ALL_TASKS = ("ablation", "stress", "roc_pr", "gradcam", "label_eff")

ROC_PR_RUN_TAGS = [
    "custom_cnn_adaptive",
    "sup_resnet50_raw",
    "sup_resnet50_gaussian",
    "sup_resnet50_adaptive",
    "ssl_linear_probe",
    "ssl_partial_finetune",
]


def _stratified_subsample(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Stratified subsample compatible with pandas 2.x and 3.x."""
    if frac >= 1.0:
        return df.reset_index(drop=True)
    parts = [
        grp.sample(frac=frac, random_state=seed)
        for _, grp in df.groupby("label_binary", sort=True)
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _stratified_cap(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Cap DataFrame to at most max_rows while preserving both binary classes."""
    if max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    frac = max_rows / len(df)
    parts = []
    for _, grp in df.groupby("label_binary", sort=True):
        n_take = max(2, int(round(len(grp) * frac)))
        n_take = min(n_take, len(grp))
        parts.append(grp.sample(n=n_take, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _build_models_spec(ckpt_dir: Path) -> List[Dict[str, str]]:
    return [
        {
            "run_tag": "sup_resnet50_raw",
            "model_name": "supervised_resnet50",
            "denoiser_mode": "raw",
            "checkpoint": str(ckpt_dir / "sup_resnet50_raw_best.pt"),
        },
        {
            "run_tag": "sup_resnet50_gaussian",
            "model_name": "supervised_resnet50",
            "denoiser_mode": "gaussian",
            "checkpoint": str(ckpt_dir / "sup_resnet50_gaussian_best.pt"),
        },
        {
            "run_tag": "sup_resnet50_adaptive",
            "model_name": "supervised_resnet50",
            "denoiser_mode": "adaptive_rician",
            "checkpoint": str(ckpt_dir / "sup_resnet50_adaptive_best.pt"),
        },
        {
            "run_tag": "ssl_partial_finetune",
            "model_name": "ssl_partial_finetune",
            "denoiser_mode": "adaptive_rician",
            "checkpoint": str(ckpt_dir / "ssl_partial_finetune_best.pt"),
        },
    ]


def run_ablation_summary(
    step6_dir: Path,
    out_dir: Path,
    log: Callable[[str], None],
) -> List[Dict[str, Any]]:
    """Run modular ablation_runner if installed; otherwise aggregate directly from eval_*.json."""
    try:
        from src.evaluation.ablation_runner import run_ablation_study

        # Copy/read from step6_dir; if out_dir differs (e.g., smoke), read from step6_dir then export to out_dir
        if step6_dir == out_dir:
            abl_df = run_ablation_study(out_dir)
        else:
            abl_df = run_ablation_study(step6_dir)
            abl_df.to_csv(out_dir / "ablation_summary.csv", index=False)
            save_json(abl_df.to_dict(orient="records"), out_dir / "ablation_summary.json")
        log("[ablation] Completed via src.evaluation.ablation_runner.")
        log("\n" + abl_df.to_string(index=False))
        return abl_df.to_dict(orient="records")
    except ImportError:
        log("[ablation] src.evaluation.ablation_runner not found; running built-in aggregator.")

    configs = [
        ("sup_resnet50_raw", "1. Raw + Sup-ResNet50"),
        ("sup_resnet50_gaussian", "2. Gaussian + Sup-ResNet50"),
        ("sup_resnet50_adaptive", "3. Adaptive Wavelet-NLM + Sup-ResNet50"),
        ("ssl_partial_finetune", "4. Adaptive + Noise-Invariant SimCLR (Proposed)"),
    ]
    metric_keys = ("accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "f1", "f2", "sensitivity_recall", "specificity")
    rows: List[Dict[str, Any]] = []
    for tag, label in configs:
        eval_path = step6_dir / f"eval_{tag}.json"
        if not eval_path.exists():
            log(f"[ablation] WARNING: Missing {eval_path}, skipping {tag}.")
            continue
        data = _load_json_if_exists(eval_path)
        m = data.get("test_metrics_tuned", data.get("test_metrics", {}))
        row: Dict[str, Any] = {
            "run_tag": tag,
            "configuration": label,
            "best_threshold": round(float(data.get("best_threshold", 0.5)), 4),
        }
        for k in metric_keys:
            row[k] = round(float(m.get(k, float("nan"))), 4)
        rows.append(row)

    abl_df = pd.DataFrame(rows)
    if not abl_df.empty:
        base = abl_df.iloc[0]
        for k in ("balanced_accuracy", "roc_auc", "pr_auc", "f2"):
            abl_df[f"delta_{k}"] = (abl_df[k] - base[k]).round(4)
        abl_df.to_csv(out_dir / "ablation_summary.csv", index=False)
        save_json(abl_df.to_dict(orient="records"), out_dir / "ablation_summary.json")
        log("\n" + abl_df.to_string(index=False))
    return abl_df.to_dict(orient="records")


def plot_roc_pr_curves(
    step6_dir: Path,
    out_dir: Path,
    run_tags: List[str],
    log: Callable[[str], None],
) -> List[str]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plotted: List[str] = []
    for tag in run_tags:
        p = step6_dir / f"preds_{tag}.csv"
        if not p.exists():
            log(f"[roc_pr] Missing {p.name}, skipping.")
            continue
        df = pd.read_csv(p)
        fpr, tpr, _ = roc_curve(df["label_binary"], df["prob_tumor"])
        prec, rec, _ = precision_recall_curve(df["label_binary"], df["prob_tumor"])
        ax1.plot(fpr, tpr, linewidth=2, label=tag)
        ax2.plot(rec, prec, linewidth=2, label=tag)
        plotted.append(tag)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set_title("ROC Curve (Clean Leakage-Free Test)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(True, alpha=0.3)
    if plotted:
        ax1.legend(fontsize=8)

    ax2.set_title("Precision-Recall Curve (Clean Leakage-Free Test)")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision")
    ax2.grid(True, alpha=0.3)
    if plotted:
        ax2.legend(fontsize=8)

    fig.tight_layout()
    save_path = out_dir / "roc_pr_curves.png"
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    log(f"[roc_pr] Saved {save_path} ({len(plotted)} models plotted).")
    return plotted


def run_label_efficiency(
    base_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    df: pd.DataFrame,
    step6_dir: Path,
    out_dir: Path,
    ssl_ckpt: Path,
    fractions: Iterable[float],
    subset_epochs: int,
    force: bool,
    log: Callable[[str], None],
) -> pd.DataFrame:
    """Compare Supervised ResNet50 vs SSL Partial Fine-tune across label fractions (pandas 3.x safe)."""
    seed = int(base_cfg["seed"])
    image_size = int(base_cfg["image_size"])
    num_workers = int(base_cfg.get("num_workers", 2))

    train_full = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    le_cfg = copy.deepcopy(train_cfg)
    le_cfg["supervised_resnet50"]["epochs"] = subset_epochs
    le_cfg["ssl_partial_finetune"]["epochs"] = subset_epochs

    rows: List[Dict[str, Any]] = []
    for frac in fractions:
        pct = int(round(frac * 100))
        sub = _stratified_subsample(train_full, frac=frac, seed=seed)

        specs = [
            ("supervised_resnet50", "sup_resnet50_adaptive" if pct == 100 else f"le_{pct}pct_sup", None),
            ("ssl_partial_finetune", "ssl_partial_finetune" if pct == 100 else f"le_{pct}pct_ssl", ssl_ckpt),
        ]

        for m_name, tag, ckpt in specs:
            # Check cache in out_dir first, then step6_dir (especially for 100% runs)
            cached = None
            if not force:
                for search_dir in (out_dir, step6_dir):
                    cand = search_dir / f"eval_{tag}.json"
                    if cand.exists():
                        cached = _load_json_if_exists(cand)
                        log(f"[label_eff {pct}%] Loaded cached {cand}")
                        break

            if cached is not None:
                res = cached
            else:
                t0 = time.time()
                log(f"[label_eff {pct}%] Training {tag} on {len(sub)} samples ({subset_epochs} epochs)...")
                res = train_single_classifier(
                    model_name=m_name,
                    train_df=sub,
                    val_df=val_df,
                    test_df=test_df,
                    train_cfg=train_cfg if pct == 100 else le_cfg,
                    out_dir=out_dir,
                    img_col="proc_path",
                    run_tag=tag,
                    ssl_ckpt_path=ckpt,
                    image_size=image_size,
                    num_workers=num_workers,
                )
                log(f"[label_eff {pct}%] Finished {tag} in {time.time() - t0:.1f}s")

            m = res["test_metrics_tuned"]
            rows.append(
                {
                    "label_fraction": frac,
                    "label_percent": pct,
                    "n_train": len(sub),
                    "model": m_name,
                    "run_tag": tag,
                    "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
                    "roc_auc": round(float(m["roc_auc"]), 4),
                    "pr_auc": round(float(m["pr_auc"]), 4),
                    "f2": round(float(m["f2"]), 4),
                    "sensitivity_recall": round(float(m["sensitivity_recall"]), 4),
                    "specificity": round(float(m["specificity"]), 4),
                }
            )

    le_df = pd.DataFrame(rows).sort_values(["label_percent", "model"]).reset_index(drop=True)
    le_df.to_csv(out_dir / "label_efficiency.csv", index=False)
    save_json(le_df.to_dict(orient="records"), out_dir / "label_efficiency.json")
    _plot_label_efficiency(le_df, out_dir / "label_efficiency_curve.png")
    log("\n" + le_df.to_string(index=False))
    return le_df


def _plot_label_efficiency(le_df: pd.DataFrame, save_path: Path) -> None:
    if le_df.empty:
        return
    metrics = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("f2", "F2-Score"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True)
    style_map = {
        "supervised_resnet50": ("Supervised ResNet50", "#457b9d", "o", "--"),
        "ssl_partial_finetune": ("SimCLR Partial Fine-tune (Proposed)", "#e76f51", "s", "-"),
    }

    for ax, (col, title) in zip(axes, metrics):
        for model_name, (label, color, marker, ls) in style_map.items():
            sub = le_df[le_df["model"] == model_name].sort_values("label_percent")
            if sub.empty:
                continue
            ax.plot(sub["label_percent"], sub[col], label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Labeled Train Data (%)")
        ax.set_xticks(sorted(le_df["label_percent"].unique()))
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Test Score")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 7 (Stage 5): Ablation, Noise Stress-Test, ROC/PR, Grad-CAM Gallery & Label Efficiency."
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--prep-config", default="configs/preprocess.yaml")
    parser.add_argument("--train-config", default="configs/train_binary.yaml")
    parser.add_argument("--only", nargs="*", choices=ALL_TASKS, default=None, help="Run selected Stage 5 tasks only.")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test into artifacts/step7_smoke.")
    parser.add_argument("--max-test", type=int, default=None, help="Stratified cap on test samples.")
    parser.add_argument("--max-train", type=int, default=None, help="Stratified cap on train samples (for label_eff).")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.10, 0.25, 0.50, 1.00])
    parser.add_argument("--subset-epochs", type=int, default=8, help="Epochs for label efficiency subsets.")
    parser.add_argument("--rician-sigma", type=float, default=0.12, help="Rician sigma for Grad-CAM gallery.")
    parser.add_argument("--force", action="store_true", help="Ignore cached eval_le_*.json in label efficiency.")
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / args.base_config)
    prep_cfg = load_yaml(ROOT / args.prep_config)
    train_cfg = load_yaml(ROOT / args.train_config)

    real_artifacts_dir = ROOT / base_cfg["artifacts_dir"]
    real_ssl_ckpt = real_artifacts_dir / "checkpoints" / "simclr_resnet50_best.pt"

    if args.smoke:
        base_cfg = copy.deepcopy(base_cfg)
        train_cfg = copy.deepcopy(train_cfg)
        base_cfg["num_workers"] = 0
        train_cfg["batch_size"] = 8
        out_dir = real_artifacts_dir / "step7_smoke"
        smoke_step6 = real_artifacts_dir / "step6_smoke"
        step6_dir = smoke_step6 if (smoke_step6 / "checkpoints").exists() else real_artifacts_dir
        args.max_test = args.max_test or 24
        args.max_train = args.max_train or 48
        args.subset_epochs = 1
        args.fractions = [0.50, 1.00]
    else:
        out_dir = real_artifacts_dir
        step6_dir = real_artifacts_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(base_cfg["seed"])
    set_seed(seed)

    selected = set(args.only) if args.only else set(ALL_TASKS)
    df = pd.read_csv(ROOT / base_cfg["manifest_path"])
    if args.max_train is not None:
        tr = _stratified_cap(df[df["split"] == "train"], args.max_train, seed)
        va = _stratified_cap(df[df["split"] == "val"], args.max_train, seed)
        te = _stratified_cap(df[df["split"] == "test"], args.max_test or args.max_train, seed)
        df = pd.concat([tr, va, te], ignore_index=True)

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.max_test is not None:
        test_df = _stratified_cap(test_df, args.max_test, seed)

    processor = MRIProcessor(prep_cfg, target_size=int(base_cfg["image_size"]))
    models_spec = _build_models_spec(step6_dir / "checkpoints")

    with open(out_dir / "benchmark_log.txt", "a", encoding="utf-8") as logf:
        def log(msg: str) -> None:
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

        t_start = time.time()
        mode_str = "SMOKE" if args.smoke else "FULL"
        log(f"\n===== Step 7 ({mode_str}) started at {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        log(f"Tasks: {sorted(selected)} | test_n={len(test_df)} | step6_dir={step6_dir} | out_dir={out_dir}")

        summary: Dict[str, Any] = {}

        if "ablation" in selected:
            t0 = time.time()
            summary["ablation"] = run_ablation_summary(step6_dir, out_dir, log)
            log(f"[ablation] Done in {time.time() - t0:.1f}s")

        if "stress" in selected:
            t0 = time.time()
            available_specs = [m for m in models_spec if Path(m["checkpoint"]).exists()]
            missing_specs = [m["run_tag"] for m in models_spec if not Path(m["checkpoint"]).exists()]
            if missing_specs:
                log(f"[stress] WARNING: Missing checkpoints for {missing_specs}, skipping them.")
            if available_specs:
                log(f"[stress] Running Noise Stress-Test on {len(available_specs)} model(s)...")
                run_noise_stress_test(
                    models_spec=available_specs,
                    test_df=test_df,
                    processor=processor,
                    out_dir=out_dir,
                    batch_size=int(train_cfg["batch_size"]),
                    num_workers=int(base_cfg.get("num_workers", 2)),
                    seed=seed,
                )
                summary["stress_models_evaluated"] = [m["run_tag"] for m in available_specs]
                log(f"[stress] Done in {time.time() - t0:.1f}s")
            else:
                log("[stress] ERROR: No valid checkpoints found. Run Step 6 first.")

        if "roc_pr" in selected:
            t0 = time.time()
            summary["roc_pr_models"] = plot_roc_pr_curves(step6_dir, out_dir, ROC_PR_RUN_TAGS, log)
            log(f"[roc_pr] Done in {time.time() - t0:.1f}s")

        if "gradcam" in selected:
            t0 = time.time()
            target_spec = models_spec[-1]
            if Path(target_spec["checkpoint"]).exists():
                log(f"[gradcam] Generating Grad-CAM gallery for {target_spec['run_tag']} (rician_sigma={args.rician_sigma})...")
                generate_gradcam_gallery(
                    model_spec=target_spec,
                    test_df=test_df,
                    processor=processor,
                    out_dir=out_dir,
                    rician_sigma=args.rician_sigma,
                    seed=seed,
                )
                summary["gradcam"] = {"model": target_spec["run_tag"], "rician_sigma": args.rician_sigma}
                log(f"[gradcam] Done in {time.time() - t0:.1f}s")
            else:
                log(f"[gradcam] WARNING: Checkpoint not found: {target_spec['checkpoint']}")

        if "label_eff" in selected:
            t0 = time.time()
            le_df = run_label_efficiency(
                base_cfg=base_cfg,
                train_cfg=train_cfg,
                df=df,
                step6_dir=step6_dir,
                out_dir=out_dir,
                ssl_ckpt=real_ssl_ckpt,
                fractions=args.fractions,
                subset_epochs=args.subset_epochs,
                force=args.force,
                log=log,
            )
            summary["label_efficiency"] = le_df.to_dict(orient="records")
            log(f"[label_eff] Done in {time.time() - t0:.1f}s")

        # Merge incrementally into step7_results.json so --only runs never erase prior results
        results_path = out_dir / "step7_results.json"
        existing = _load_json_if_exists(results_path)
        existing.update(summary)
        save_json(existing, results_path)

        log(f"===== Step 7 finished in {time.time() - t_start:.1f}s | Results: {results_path} =====")


if __name__ == "__main__":
    main()
