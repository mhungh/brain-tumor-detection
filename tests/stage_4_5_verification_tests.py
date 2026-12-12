"""Verification tests for Step 6 (Stage 4) and Step 7 (Stage 5) artifacts and metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

EXPECTED_STEP6_TAGS = [
    "custom_cnn_adaptive",
    "sup_resnet50_raw",
    "sup_resnet50_gaussian",
    "sup_resnet50_adaptive",
    "ssl_linear_probe",
    "ssl_partial_finetune",
]


def test_step6_comparison_table_and_checkpoints() -> None:
    comp_csv = ARTIFACTS / "model_comparison.csv"
    if not comp_csv.exists():
        pytest.skip("Step 6 has not been executed yet (artifacts/model_comparison.csv missing).")

    df = pd.read_csv(comp_csv)
    assert len(df) >= 7, "Expected majority baseline + 6 trained models in model_comparison.csv"
    assert not df.isna().any().any(), "NaN values found in model_comparison.csv"

    for tag in EXPECTED_STEP6_TAGS:
        eval_json = ARTIFACTS / f"eval_{tag}.json"
        ckpt_pt = ARTIFACTS / "checkpoints" / f"{tag}_best.pt"
        assert eval_json.exists(), f"Missing evaluation report: {eval_json}"
        assert ckpt_pt.exists(), f"Missing model checkpoint: {ckpt_pt}"

        with open(eval_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        tau = float(data["best_threshold"])
        assert 0.0 < tau < 1.0, f"Invalid tuned threshold {tau} for {tag}"

        metrics = data["test_metrics_tuned"]
        for k in ("accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "f1", "f2", "sensitivity_recall"):
            val = float(metrics[k])
            assert not math.isnan(val) and 0.0 <= val <= 1.0, f"Invalid metric {k}={val} for {tag}"


def test_step7_evaluation_artifacts() -> None:
    roc_pr = ARTIFACTS / "roc_pr_curves.png"
    if not roc_pr.exists():
        pytest.skip("Step 7 has not been executed yet (artifacts/roc_pr_curves.png missing).")

    expected_files = [
        ARTIFACTS / "roc_pr_curves.png",
        ARTIFACTS / "ablation_summary.csv",
        ARTIFACTS / "ablation_comparison.png",
        ARTIFACTS / "label_efficiency_full.csv",
        ARTIFACTS / "label_efficiency_curve.png",
    ]
    for p in expected_files:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Step 7 artifact: {p}"

    ab_df = pd.read_csv(ARTIFACTS / "ablation_summary.csv")
    assert not ab_df.empty and not ab_df.isna().any().any()

    le_df = pd.read_csv(ARTIFACTS / "label_efficiency_full.csv")
    assert set(le_df["label_pct"].unique()).issuperset({10, 25, 50, 100})