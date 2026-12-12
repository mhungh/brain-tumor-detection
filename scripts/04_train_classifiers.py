"""Step 6 (Stage 4): Train baselines + SSL Linear Probe + SSL Partial Fine-tuning.

Merged best features:
  - 100% compatible with configs/base.yaml, configs/train_binary.yaml, and src/training/train_classifier.py
  - CLI controls: --check-data, --smoke, --only, --max-per-split, --force
  - Safe resume via cached eval_{tag}.json (unless --force is set)
  - Persistent timestamped logging to artifacts/train_log.txt

Examples:
  python scripts/04_train_classifiers.py --check-data
  python scripts/04_train_classifiers.py --smoke
  python scripts/04_train_classifiers.py --only ssl_linear_probe ssl_partial_finetune
  python scripts/04_train_classifiers.py --only ssl_partial_finetune --force
  python scripts/04_train_classifiers.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train_classifier import evaluate_majority_baseline, train_single_classifier
from src.utils.io import load_yaml, save_json
from src.utils.seed import set_seed

ALL_MODEL_KEYS: List[str] = [
    "majority_baseline",
    "custom_cnn",
    "sup_resnet50_raw",
    "sup_resnet50_gaussian",
    "sup_resnet50_adaptive",
    "ssl_linear_probe",
    "ssl_partial_finetune",
]

METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
    "f1",
    "f2",
    "sensitivity_recall",
    "specificity",
)


def _stratified_cap(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Cap a split DataFrame to at most max_rows while preserving both binary classes."""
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


def check_data(base_cfg: Dict[str, Any]) -> None:
    """Verify clean_manifest.csv, cached preprocessed images, and SSL checkpoint."""
    manifest_path = ROOT / base_cfg["manifest_path"]
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path)
    label_col = "label_name" if "label_name" in df.columns else "label_binary"
    print(f"Manifest: {manifest_path} ({len(df)} rows)")
    print("Split x Label distribution:")
    print(df.groupby(["split", label_col]).size().unstack(fill_value=0))

    for col in ("proc_path", "gauss_path", "raw_path"):
        if col not in df.columns:
            print(f"  [{col}] MISSING column in manifest!")
            continue
        paths = df[col].dropna().astype(str).tolist()
        missing = [p for p in paths if not Path(p).exists()]
        if missing:
            print(f"  [{col}] ERROR: {len(missing)}/{len(df)} files missing (e.g., {missing[0]})")
        else:
            print(f"  [{col}] OK: {len(paths)}/{len(df)} files verified (e.g., {paths[0]})")

    ssl_ckpt = ROOT / base_cfg["artifacts_dir"] / "checkpoints" / "simclr_resnet50_best.pt"
    if ssl_ckpt.exists():
        size_mb = ssl_ckpt.stat().st_size / (1024 * 1024)
        print(f"  [ssl_ckpt] OK: {ssl_ckpt} ({size_mb:.1f} MB)")
    else:
        print(f"  [ssl_ckpt] WARNING: Missing {ssl_ckpt} (required for SSL models)")


def apply_smoke_overrides(
    base_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Return lightweight copies of configs for fast end-to-end smoke testing."""
    b_cfg = copy.deepcopy(base_cfg)
    t_cfg = copy.deepcopy(train_cfg)

    b_cfg["num_workers"] = 0
    b_cfg["artifacts_dir"] = str(Path(base_cfg["artifacts_dir"]) / "step6_smoke")
    t_cfg["batch_size"] = 8
    for section in ("custom_cnn", "supervised_resnet50", "ssl_linear_probe", "ssl_partial_finetune"):
        if section in t_cfg and isinstance(t_cfg[section], dict):
            t_cfg[section]["epochs"] = 1
    return b_cfg, t_cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 6 (Stage 4): Train binary classifiers, baselines, and SSL models."
    )
    parser.add_argument("--base-config", default="configs/base.yaml", help="Path to base.yaml")
    parser.add_argument("--train-config", default="configs/train_binary.yaml", help="Path to train_binary.yaml")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=ALL_MODEL_KEYS,
        default=None,
        help="Run only specific model(s) from the Step 6 suite.",
    )
    parser.add_argument("--check-data", action="store_true", help="Verify manifest, cached images, and SSL checkpoint.")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-epoch smoke test into artifacts/step6_smoke.")
    parser.add_argument("--max-per-split", type=int, default=None, help="Cap samples per split (stratified).")
    parser.add_argument("--force", action="store_true", help="Ignore cached eval_*.json and retrain.")
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / args.base_config)
    train_cfg = load_yaml(ROOT / args.train_config)

    if args.check_data:
        check_data(base_cfg)
        return

    # Always resolve SSL checkpoint from the real artifacts_dir before smoke override
    real_ssl_ckpt = ROOT / base_cfg["artifacts_dir"] / "checkpoints" / "simclr_resnet50_best.pt"

    if args.smoke:
        base_cfg, train_cfg = apply_smoke_overrides(base_cfg, train_cfg)
        if args.max_per_split is None:
            args.max_per_split = 48

    seed = int(base_cfg["seed"])
    set_seed(seed)

    out_dir = ROOT / base_cfg["artifacts_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / base_cfg["manifest_path"])
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if args.max_per_split is not None:
        train_df = _stratified_cap(train_df, args.max_per_split, seed)
        val_df = _stratified_cap(val_df, args.max_per_split, seed)
        test_df = _stratified_cap(test_df, args.max_per_split, seed)

    image_size = int(base_cfg["image_size"])
    num_workers = int(base_cfg.get("num_workers", 2))
    selected = set(args.only) if args.only else set(ALL_MODEL_KEYS)

    # Model registry matching scripts/05_evaluate_all.py and ablation_runner.py
    model_specs: List[Dict[str, Any]] = [
        {
            "key": "custom_cnn",
            "model_name": "custom_cnn",
            "img_col": "proc_path",
            "run_tag": "custom_cnn_adaptive",
            "ssl_ckpt_path": None,
        },
        {
            "key": "sup_resnet50_raw",
            "model_name": "supervised_resnet50",
            "img_col": "raw_path",
            "run_tag": "sup_resnet50_raw",
            "ssl_ckpt_path": None,
        },
        {
            "key": "sup_resnet50_gaussian",
            "model_name": "supervised_resnet50",
            "img_col": "gauss_path",
            "run_tag": "sup_resnet50_gaussian",
            "ssl_ckpt_path": None,
        },
        {
            "key": "sup_resnet50_adaptive",
            "model_name": "supervised_resnet50",
            "img_col": "proc_path",
            "run_tag": "sup_resnet50_adaptive",
            "ssl_ckpt_path": None,
        },
        {
            "key": "ssl_linear_probe",
            "model_name": "ssl_linear_probe",
            "img_col": "proc_path",
            "run_tag": "ssl_linear_probe",
            "ssl_ckpt_path": real_ssl_ckpt,
        },
        {
            "key": "ssl_partial_finetune",
            "model_name": "ssl_partial_finetune",
            "img_col": "proc_path",
            "run_tag": "ssl_partial_finetune",
            "ssl_ckpt_path": real_ssl_ckpt,
        },
    ]

    with open(out_dir / "train_log.txt", "a", encoding="utf-8") as logf:
        def log(msg: str) -> None:
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

        t_start = time.time()
        mode_str = "SMOKE" if args.smoke else "FULL"
        log(f"\n===== Step 6 ({mode_str}) started at {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        log(f"Splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | out_dir={out_dir}")
        log(f"Selected models: {sorted(selected)}")

        all_results: Dict[str, Any] = {}

        if "majority_baseline" in selected:
            t0 = time.time()
            all_results["majority_baseline"] = evaluate_majority_baseline(train_df, test_df)
            log(f"[majority_baseline] Done in {time.time() - t0:.2f}s")

        def _run_or_load(spec: Dict[str, Any]) -> Dict[str, Any]:
            tag = spec["run_tag"]
            eval_file = out_dir / f"eval_{tag}.json"
            if eval_file.exists() and not args.force:
                log(f"[{tag}] Found cached {eval_file.name}, loading result (use --force to retrain).")
                with open(eval_file, "r", encoding="utf-8") as f:
                    return json.load(f)

            t0 = time.time()
            log(f"[{tag}] Training {spec['model_name']} (img_col={spec['img_col']})...")
            kwargs: Dict[str, Any] = {
                "model_name": spec["model_name"],
                "train_df": train_df,
                "val_df": val_df,
                "test_df": test_df,
                "train_cfg": train_cfg,
                "out_dir": out_dir,
                "img_col": spec["img_col"],
                "run_tag": tag,
                "image_size": image_size,
                "num_workers": num_workers,
            }
            if spec["ssl_ckpt_path"] is not None:
                kwargs["ssl_ckpt_path"] = spec["ssl_ckpt_path"]
            res = train_single_classifier(**kwargs)
            log(f"[{tag}] Completed in {time.time() - t0:.1f}s | best_threshold={res.get('best_threshold')}")
            return res

        for spec in model_specs:
            if spec["key"] in selected:
                all_results[spec["key"]] = _run_or_load(spec)

        # Build comparison table for executed models
        summary_rows = []
        for k, res in all_results.items():
            if k == "majority_baseline":
                m = res["test_metrics"]
                row = {"model": k, "threshold": 0.5}
            else:
                m = res["test_metrics_tuned"]
                row = {"model": k, "threshold": res["best_threshold"]}
            for kk in METRIC_KEYS:
                row[kk] = round(float(m[kk]), 4)
            summary_rows.append(row)

        summary_df = pd.DataFrame(summary_rows)
        # Only overwrite main model_comparison when running all models (or in smoke dir)
        if args.only is None or args.smoke:
            summary_df.to_csv(out_dir / "model_comparison.csv", index=False)
            save_json(summary_rows, out_dir / "model_comparison.json")
        else:
            summary_df.to_csv(out_dir / "model_comparison_partial.csv", index=False)

        log("\n=== MODEL COMPARISON (CLEAN TEST SPLIT) ===")
        log(summary_df.to_string(index=False))
        log(f"===== Step 6 finished in {time.time() - t_start:.1f}s =====")


if __name__ == "__main__":
    main()
