"""Step 3 (Stage 1): Audit dataset, deduplicate MD5+dHash+SSIM, and build leakage-free splits."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.deduplicate import build_clean_manifest
from src.utils.io import load_yaml, save_json


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "base.yaml")
    dedup_cfg = cfg["deduplication"]

    df, report = build_clean_manifest(
        dataset_root=ROOT / cfg["dataset_root"],
        manifest_out=ROOT / cfg["manifest_path"],
        report_out=ROOT / cfg["dedup_report_path"],
        dhash_size=int(dedup_cfg["dhash_size"]),
        max_hamming=int(dedup_cfg["max_hamming_distance"]),
        min_ssim=float(dedup_cfg["min_ssim_confirm"]),
        split_ratios=cfg["split_ratios"],
        seed=int(cfg["seed"]),
    )
    save_json(report, ROOT / cfg["dedup_report_path"])
    print("Clean manifest saved:", ROOT / cfg["manifest_path"])
    print("Report:", report)


if __name__ == "__main__":
    main()
