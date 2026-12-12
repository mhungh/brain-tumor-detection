"""Step 5 (Stage 3): Run Noise-Invariant SimCLR SSL pretraining."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train_ssl import train_simclr_ssl
from src.utils.io import load_yaml
from src.utils.seed import set_seed


def main() -> None:
    base_cfg = load_yaml(ROOT / "configs" / "base.yaml")
    ssl_cfg = load_yaml(ROOT / "configs" / "ssl_simclr.yaml")
    set_seed(int(base_cfg["seed"]))

    df = pd.read_csv(ROOT / base_cfg["manifest_path"])
    train_df = df[df["split"] == "train"].reset_index(drop=True)

    summary = train_simclr_ssl(
        train_df=train_df,
        ssl_cfg=ssl_cfg,
        out_dir=ROOT / base_cfg["artifacts_dir"],
        image_size=int(base_cfg["image_size"]),
        num_workers=int(base_cfg.get("num_workers", 2)),
        seed=int(base_cfg["seed"]),
    )
    print("SSL Pretraining complete:", summary["best_checkpoint"], "Loss:", summary["best_nt_xent_loss"])


if __name__ == "__main__":
    main()
