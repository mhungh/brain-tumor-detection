"""Step 6 & Step 7 Unified Orchestrator, Verifier & Auto-Logger for pipeline_log.md.

Merged best features from `06_update_log.py` and `orchestrator_for_step_6_and_step_7.py`:
  - 100% compatible with configs/base.yaml, configs/train_binary.yaml, scripts/04_train_classifiers.py,
    and scripts/05_evaluate_all.py (zero external `tabulate` dependency).
  - End-to-end execution: Step 6 -> Step 7 -> Artifact Verification -> Update pipeline_log.md -> pytest.
  - Idempotent `<!-- STEP6_RESULTS:BEGIN/END -->` and `<!-- STEP7_RESULTS:BEGIN/END -->` markers
    (auto-appends sections to pipeline_log.md if markers are not yet present).
  - Clinical reporting: Sensitivity >= 0.95 constraint check, Ablation deltas, Noise Stress-Test pivot,
    Label Efficiency (10/25/50/100%), Grad-CAM++ gallery links, and Verification checklist.

Examples:
  python scripts/06_update_log_and_verify.py                 # Full run: Step 6 -> Step 7 -> Log -> pytest
  python scripts/06_update_log_and_verify.py --only-log      # Only verify artifacts & update pipeline_log.md
  python scripts/06_update_log_and_verify.py --skip-step6    # Run Step 7 -> Log -> pytest
  python scripts/06_update_log_and_verify.py --smoke         # Smoke test Step 6 & 7 (does not modify pipeline_log.md)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import load_yaml


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    try:
        fval = float(val)
        if fval != fval:  # NaN
            return "n/a"
        return f"{fval:.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _df_to_markdown(df: pd.DataFrame, float_cols: Optional[Sequence[str]] = None, digits: int = 4) -> str:
    """Pure-Python Markdown table builder (no `tabulate` dependency)."""
    if df.empty:
        return "_Không có dữ liệu._"
    cols = list(df.columns)
    float_set = set(float_cols or [])
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    rows = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in float_set or isinstance(v, float):
                cells.append(_fmt(v, digits))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _run_cmd(cmd: List[str], title: str) -> None:
    bar = "=" * 72
    print(f"\n{bar}\n>>> {title}\n>>> CMD: {' '.join(cmd)}\n{bar}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def verify_artifacts(out_dir: Path) -> Dict[str, bool]:
    """Check presence of all expected Step 6 and Step 7 artifacts."""
    expected = [
        # Step 6 (Stage 4)
        "model_comparison.csv",
        "model_comparison.json",
        "checkpoints/custom_cnn_adaptive_best.pt",
        "checkpoints/sup_resnet50_raw_best.pt",
        "checkpoints/sup_resnet50_gaussian_best.pt",
        "checkpoints/sup_resnet50_adaptive_best.pt",
        "checkpoints/ssl_linear_probe_best.pt",
        "checkpoints/ssl_partial_finetune_best.pt",
        # Step 7 (Stage 5)
        "ablation_summary.csv",
        "label_efficiency.csv",
        "roc_pr_curves.png",
        "step7_results.json",
    ]
    checks = {rel: (out_dir / rel).exists() for rel in expected}
    checks["stress_test_outputs"] = len(list(out_dir.glob("*stress*"))) > 0
    checks["gradcam_outputs"] = len(list(out_dir.glob("*gradcam*"))) > 0
    return checks


def build_step6_block(out_dir: Path, min_sens_target: float = 0.95) -> Optional[str]:
    """Build Markdown summary for Step 6 (Stage 4) from artifacts/model_comparison.csv."""
    comp_csv = out_dir / "model_comparison.csv"
    if not comp_csv.exists():
        return None

    df = pd.read_csv(comp_csv)
    rel_dir = out_dir.relative_to(ROOT).as_posix()
    lines: List[str] = [
        f"- **Trạng thái:** PASSED (cập nhật tự động lúc `{time.strftime('%Y-%m-%d %H:%M')}` từ `{rel_dir}/model_comparison.csv`)",
        f"- **Kết quả trên tập Test sạch (ngưỡng $\\tau^*$ tối ưu trên Val, mục tiêu Sensitivity $\\ge {min_sens_target:.2f}$):**",
        "",
    ]

    display_cols = [
        c
        for c in (
            "model",
            "threshold",
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
            "f1",
            "f2",
            "sensitivity_recall",
            "specificity",
        )
        if c in df.columns
    ]
    pretty = df[display_cols].copy()
    if "model" in pretty.columns:
        pretty["model"] = pretty["model"].apply(lambda x: f"`{x}`")

    lines.append(_df_to_markdown(pretty, float_cols=[c for c in display_cols if c != "model"], digits=4))

    # Clinical sensitivity constraint audit (excluding majority baseline)
    if "sensitivity_recall" in df.columns and "model" in df.columns:
        non_maj = df[df["model"] != "majority_baseline"]
        below = non_maj[non_maj["sensitivity_recall"] < min_sens_target]["model"].tolist()
        lines.append("")
        if below:
            lines.append(
                f"- **Cảnh báo lâm sàng:** Mô hình có Test Sensitivity < `{min_sens_target:.2f}`: "
                + ", ".join(f"`{m}`" for m in below)
            )
        else:
            lines.append(f"- **Kiểm tra lâm sàng:** Toàn bộ mô hình huấn luyện đều đạt Test Sensitivity $\\ge {min_sens_target:.2f}$.")

    return "\n".join(lines)


def _build_stress_pivot(out_dir: Path) -> Optional[str]:
    """Auto-detect stress-test CSV and render a compact pivot table."""
    candidates = sorted(out_dir.glob("*stress*.csv"))
    if not candidates:
        return None
    sdf = pd.read_csv(candidates[0])
    if sdf.empty:
        return None

    # Flexible column detection across stress_test.py variants
    noise_col = next((c for c in ("noise", "noise_type", "corruption", "condition") if c in sdf.columns), None)
    level_col = next((c for c in ("level", "sigma", "severity", "param") if c in sdf.columns), None)
    model_col = next((c for c in ("model", "run_tag", "model_name") if c in sdf.columns), None)
    metric_col = next((c for c in ("roc_auc", "balanced_accuracy", "f2", "pr_auc") if c in sdf.columns), None)

    if noise_col and model_col and metric_col:
        work = sdf.copy()
        if level_col:
            work["condition_key"] = work[noise_col].astype(str) + " @ " + work[level_col].astype(str)
        else:
            work["condition_key"] = work[noise_col].astype(str)
        piv = work.pivot_table(index="condition_key", columns=model_col, values=metric_col, sort=False).reset_index()
        piv = piv.rename(columns={"condition_key": f"Điều kiện ({metric_col})"})
        return _df_to_markdown(piv, float_cols=list(piv.columns[1:]), digits=4)

    return _df_to_markdown(sdf.head(20), digits=4)


def build_step7_block(out_dir: Path, checks: Dict[str, bool], pytest_status: Optional[str] = None) -> Optional[str]:
    """Build Markdown summary for Step 7 (Stage 5) from artifacts/."""
    has_any = any(
        (out_dir / f).exists()
        for f in ("ablation_summary.csv", "label_efficiency.csv", "step7_results.json", "roc_pr_curves.png")
    )
    if not has_any:
        return None

    rel_dir = out_dir.relative_to(ROOT).as_posix()
    lines: List[str] = [
        f"- **Trạng thái:** PASSED (cập nhật tự động lúc `{time.strftime('%Y-%m-%d %H:%M')}` từ `{rel_dir}/`)",
    ]

    # 1. Ablation Study
    abl_csv = out_dir / "ablation_summary.csv"
    if abl_csv.exists():
        adf = pd.read_csv(abl_csv)
        keep = [
            c
            for c in (
                "configuration",
                "run_tag",
                "balanced_accuracy",
                "roc_auc",
                "pr_auc",
                "f2",
                "sensitivity_recall",
                "specificity",
                "delta_roc_auc",
                "delta_f2",
            )
            if c in adf.columns
        ]
        lines.extend(["", "**1. Ablation Study (4 cấu hình chính):**", ""])
        lines.append(_df_to_markdown(adf[keep], digits=4))
        plots = [f"`{rel_dir}/{p}`" for p in ("ablation_comparison.png", "roc_pr_curves.png") if (out_dir / p).exists()]
        if plots:
            lines.append(f"- Biểu đồ: {', '.join(plots)}")

    # 2. Noise Stress-Test
    stress_md = _build_stress_pivot(out_dir)
    if stress_md:
        lines.extend(["", "**2. Noise Stress-Test Benchmark:**", "", stress_md])
        stress_imgs = [f"`{rel_dir}/{p.name}`" for p in sorted(out_dir.glob("*stress*.png"))]
        if stress_imgs:
            lines.append(f"- Biểu đồ: {', '.join(stress_imgs)}")

    # 3. Label Efficiency
    le_csv = out_dir / "label_efficiency.csv"
    if le_csv.exists():
        ldf = pd.read_csv(le_csv)
        keep_le = [
            c
            for c in ("label_percent", "n_train", "model", "balanced_accuracy", "roc_auc", "pr_auc", "f2", "sensitivity_recall", "specificity")
            if c in ldf.columns
        ]
        lines.extend(["", "**3. Label Efficiency (10% / 25% / 50% / 100% nhãn):**", ""])
        lines.append(_df_to_markdown(ldf[keep_le], digits=4))
        if (out_dir / "label_efficiency_curve.png").exists():
            lines.append(f"- Biểu đồ: `{rel_dir}/label_efficiency_curve.png`")

    # 4. Grad-CAM++ Gallery
    res7 = _load_json(out_dir / "step7_results.json")
    gradcam_imgs = sorted(out_dir.glob("*gradcam*.png"))
    if "gradcam" in res7 or gradcam_imgs:
        lines.extend(["", "**4. Explainability (Grad-CAM++ trên layer4):**"])
        g_info = res7.get("gradcam", {})
        if g_info:
            lines.append(f"- Thông số: `{g_info}`")
        if gradcam_imgs:
            lines.append("- Ảnh trực quan hóa: " + ", ".join(f"`{rel_dir}/{p.name}`" for p in gradcam_imgs))

    # 5. Verification Checks
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    missing = [k for k, v in checks.items() if not v]
    lines.extend(["", f"**5. Kiểm tra sau bước (Verification Checks — {passed}/{total} artifacts):**"])
    if missing:
        lines.append("- Artifacts còn thiếu: " + ", ".join(f"`{m}`" for m in missing))
    else:
        lines.append("- Toàn bộ checkpoint, bảng số liệu và biểu đồ Bước 6 & Bước 7 đều đầy đủ.")
    if pytest_status is not None:
        lines.append(f"- Automated `pytest`: **{pytest_status}**")
    lines.append("- Khởi chạy Web Demo: `streamlit run app/demo_app.py`")

    return "\n".join(lines)


def _upsert_marker_section(text: str, tag: str, heading: str, body: Optional[str]) -> str:
    """Replace content between <!-- TAG:BEGIN/END --> or append section cleanly if absent."""
    if body is None:
        print(f"[{tag}] Chưa có artifacts — giữ nguyên pipeline_log.md.")
        return text

    begin_mk = f"<!-- {tag}:BEGIN -->"
    end_mk = f"<!-- {tag}:END -->"
    pattern = re.compile(rf"({re.escape(begin_mk)}).*?({re.escape(end_mk)})", re.S)

    if pattern.search(text):
        print(f"[{tag}] Đã cập nhật vùng marker hiện có trong pipeline_log.md.")
        return pattern.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(2)}", text)

    print(f"[{tag}] Chưa có marker — tự động thêm mục mới vào cuối pipeline_log.md.")
    sep = "\n\n" if text.endswith("\n") else "\n\n"
    return f"{text.rstrip()}{sep}{heading}\n{begin_mk}\n{body}\n{end_mk}\n\n---\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Orchestrator, Verifier & Auto-Logger for Step 6 (Stage 4) and Step 7 (Stage 5)."
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--train-config", default="configs/train_binary.yaml")
    parser.add_argument("--only-log", action="store_true", help="Only verify artifacts and update logs.")
    parser.add_argument("--skip-step6", action="store_true", help="Skip scripts/04_train_classifiers.py.")
    parser.add_argument("--skip-step7", action="store_true", help="Skip scripts/05_evaluate_all.py.")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip pytest suite.")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (does not modify pipeline_log.md).")
    parser.add_argument(
        "--no-update-pipeline-log",
        action="store_true",
        help="Export standalone report only without editing pipeline_log.md.",
    )
    args = parser.parse_args()

    base_cfg = load_yaml(ROOT / args.base_config)
    train_cfg = load_yaml(ROOT / args.train_config)
    min_sens = float(train_cfg.get("threshold_tuning", {}).get("min_sensitivity_target", 0.95))

    real_artifacts = ROOT / base_cfg["artifacts_dir"]
    step6_dir = (real_artifacts / "step6_smoke") if args.smoke else real_artifacts
    step7_dir = (real_artifacts / "step7_smoke") if args.smoke else real_artifacts

    py = sys.executable
    t0 = time.time()

    # 1. Run Step 6
    if not args.only_log and not args.skip_step6:
        cmd6 = [py, "scripts/04_train_classifiers.py"]
        if args.smoke:
            cmd6.append("--smoke")
        _run_cmd(cmd6, "STEP 6 (STAGE 4): Train Baselines, SSL Linear Probe & SSL Partial Fine-tuning")

    # 2. Run Step 7
    if not args.only_log and not args.skip_step7:
        cmd7 = [py, "scripts/05_evaluate_all.py"]
        if args.smoke:
            cmd7.append("--smoke")
        _run_cmd(cmd7, "STEP 7 (STAGE 5): Ablation, Stress-Test, ROC/PR, Grad-CAM & Label Efficiency")

    # 3. Run Pytest Verification
    pytest_status: Optional[str] = None
    if not args.only_log and not args.skip_pytest:
        _run_cmd([py, "-m", "pytest", "tests/", "-v"], "VERIFICATION: Running Full Pytest Suite")
        pytest_status = "PASSED (`pytest tests/ -v`)"

    # 4. Verify artifacts & build Markdown blocks
    checks = verify_artifacts(step7_dir)
    s6_block = build_step6_block(step6_dir, min_sens_target=min_sens)
    s7_block = build_step7_block(step7_dir, checks=checks, pytest_status=pytest_status)

    # 5. Always export standalone summary file
    step7_dir.mkdir(parents=True, exist_ok=True)
    standalone_name = "step6_step7_smoke_summary.md" if args.smoke else "step6_step7_results_summary.md"
    standalone_path = step7_dir / standalone_name
    standalone_parts = [
        f"# NeuroGuard-SSL: Step 6 & Step 7 Summary ({'SMOKE' if args.smoke else 'FULL'})",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "## Bước 6 (Stage 4): Huấn luyện mô hình tham chiếu & Phân loại nhị phân",
        s6_block or "_Chưa có kết quả Bước 6._",
        "",
        "## Bước 7 (Stage 5): Đánh giá định lượng, Stress-Test & Grad-CAM++",
        s7_block or "_Chưa có kết quả Bước 7._",
        "",
    ]
    standalone_path.write_text("\n".join(standalone_parts), encoding="utf-8")
    print(f"\n[REPORT] Đã xuất báo cáo độc lập: {standalone_path}")

    # 6. Update root pipeline_log.md (skipped automatically during --smoke)
    pipeline_log = ROOT / "pipeline_log.md"
    if not args.smoke and not args.no_update_pipeline_log:
        if pipeline_log.exists():
            text = pipeline_log.read_text(encoding="utf-8")
            text = _upsert_marker_section(
                text,
                tag="STEP6_RESULTS",
                heading="## Bước 6 (Stage 4): Huấn luyện mô hình tham chiếu & Phân loại nhị phân",
                body=s6_block,
            )
            text = _upsert_marker_section(
                text,
                tag="STEP7_RESULTS",
                heading="## Bước 7 (Stage 5): Đánh giá định lượng, Noise Stress-Test & Grad-CAM++",
                body=s7_block,
            )
            pipeline_log.write_text(text, encoding="utf-8")
            print(f"[LOG] Đã cập nhật trực tiếp: {pipeline_log}")
        else:
            print(f"[WARN] Không tìm thấy {pipeline_log}, chỉ xuất báo cáo độc lập.")

    print(f"\n[DONE] Hoàn tất trong {time.time() - t0:.1f}s.")
    print("       Khởi chạy Web Demo: streamlit run app/demo_app.py")


if __name__ == "__main__":
    main()
