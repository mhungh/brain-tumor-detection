"""Step 4 (Stage 2): Preprocess & cache adaptive_rician, gaussian, and raw images + PSNR/SSIM benchmark."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.denoisers import adaptive_rician_denoise, gaussian_denoise
from src.preprocessing.noise_estimator import estimate_noise_sigma
from src.preprocessing.noise_simulator import add_rician_noise
from src.preprocessing.pipeline import MRIProcessor
from src.utils.io import load_yaml, save_json


def _save_gray_u8(arr_01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr_01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def _process_one(
    idx: int,
    row: Dict,
    processor: MRIProcessor,
    out_root: Path,
    target_size: int,
) -> Tuple[int, str, str, str, float, str]:
    split = row["split"]
    stem = Path(row["rel_path"]).stem
    fname = f"{idx:05d}_{stem}.png"

    with Image.open(row["abs_path"]) as im:
        gray_01 = np.asarray(im.convert("L"), dtype=np.float32) / 255.0

    # 1. Proposed Adaptive Rician-Aware + CLAHE + ROI + Letterbox
    res_adapt = processor.process_array(gray_01, denoiser_mode="adaptive_rician")
    p_adapt = out_root / "adaptive_rician" / split / fname
    _save_gray_u8(res_adapt.i5_final, p_adapt)

    # 2. Baseline Gaussian + CLAHE + ROI + Letterbox
    res_gauss = processor.process_array(gray_01, denoiser_mode="gaussian")
    p_gauss = out_root / "gaussian" / split / fname
    _save_gray_u8(res_gauss.i5_final, p_gauss)

    # 3. Raw grayscale resize (ablation baseline)
    raw_resized = cv2.resize(gray_01, (target_size, target_size), interpolation=cv2.INTER_AREA)
    p_raw = out_root / "raw" / split / fname
    _save_gray_u8(raw_resized, p_raw)

    return (
        idx,
        str(p_adapt.resolve()),
        str(p_gauss.resolve()),
        str(p_raw.resolve()),
        round(res_adapt.i2_sigma_est, 4),
        res_adapt.noise_tier,
    )


def benchmark_denoisers(df: pd.DataFrame, prep_cfg: Dict, seed: int = 42) -> Dict:
    """Measure PSNR and SSIM recovery on low-noise MRI images injected with Rician noise."""
    clean_pool = df[df["noise_sigma"] < 0.8].head(150)
    rng = np.random.default_rng(seed)
    den_cfg = prep_cfg["denoiser"]
    results = {}

    for sig in (0.05, 0.10, 0.15):
        noisy_psnr, gauss_psnr, adapt_psnr = [], [], []
        noisy_ssim, gauss_ssim, adapt_ssim = [], [], []
        for _, row in clean_pool.iterrows():
            with Image.open(row["abs_path"]) as im:
                g = np.asarray(im.convert("L").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            noisy = add_rician_noise(g, sigma=sig, rng=rng)
            est = estimate_noise_sigma(noisy, method="mad_hh1", wavelet="haar")
            d_gauss, _ = gaussian_denoise(noisy, ksize=int(den_cfg["gaussian_ksize"]), sigma=float(den_cfg["gaussian_sigma"]))
            d_adapt, _ = adaptive_rician_denoise(noisy, est, den_cfg)

            noisy_psnr.append(psnr(g, noisy, data_range=1.0))
            gauss_psnr.append(psnr(g, d_gauss, data_range=1.0))
            adapt_psnr.append(psnr(g, d_adapt, data_range=1.0))

            noisy_ssim.append(ssim(g, noisy, data_range=1.0))
            gauss_ssim.append(ssim(g, d_gauss, data_range=1.0))
            adapt_ssim.append(ssim(g, d_adapt, data_range=1.0))

        results[f"rician_{sig:.2f}"] = {
            "n_samples": len(clean_pool),
            "noisy_psnr": round(float(np.mean(noisy_psnr)), 3),
            "gaussian_psnr": round(float(np.mean(gauss_psnr)), 3),
            "adaptive_rician_psnr": round(float(np.mean(adapt_psnr)), 3),
            "noisy_ssim": round(float(np.mean(noisy_ssim)), 4),
            "gaussian_ssim": round(float(np.mean(gauss_ssim)), 4),
            "adaptive_rician_ssim": round(float(np.mean(adapt_ssim)), 4),
        }
    return results


def main() -> None:
    base_cfg = load_yaml(ROOT / "configs" / "base.yaml")
    prep_cfg = load_yaml(ROOT / "configs" / "preprocess.yaml")
    manifest_path = ROOT / base_cfg["manifest_path"]
    df = pd.read_csv(manifest_path)

    target_size = int(base_cfg["image_size"])
    processor = MRIProcessor(prep_cfg, target_size=target_size)
    out_root = ROOT / base_cfg["preprocessed_dir"]

    records = df.to_dict(orient="records")
    results_map = {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [
            ex.submit(_process_one, idx, rec, processor, out_root, target_size)
            for idx, rec in enumerate(records)
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Caching MRI preprocessed"):
            idx, p_a, p_g, p_r, sig_est, tier = fut.result()
            results_map[idx] = (p_a, p_g, p_r, sig_est, tier)

    df["proc_path"] = [results_map[i][0] for i in range(len(df))]
    df["gauss_path"] = [results_map[i][1] for i in range(len(df))]
    df["raw_path"] = [results_map[i][2] for i in range(len(df))]
    df["roi_sigma_est"] = [results_map[i][3] for i in range(len(df))]
    df["noise_tier"] = [results_map[i][4] for i in range(len(df))]
    df.to_csv(manifest_path, index=False)

    bench = benchmark_denoisers(df, prep_cfg, seed=int(base_cfg["seed"]))
    tier_counts = df["noise_tier"].value_counts().to_dict()
    summary = {"tier_counts": tier_counts, "denoising_benchmark": bench}
    save_json(summary, ROOT / base_cfg["artifacts_dir"] / "denoising_benchmark.json")
    print("Tier counts:", tier_counts)
    print("Denoising benchmark:", bench)


if __name__ == "__main__":
    main()
