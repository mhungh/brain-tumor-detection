"""End-to-end explicit MRI preprocessing pipeline returning I0..I5 intermediate states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from .denoisers import adaptive_rician_denoise, gaussian_denoise
from .enhancer import apply_clahe, letterbox_resize, robust_percentile_normalize
from .noise_estimator import estimate_noise_sigma
from .roi_crop import crop_brain_roi


@dataclass
class PreprocessResult:
    i0_gray: np.ndarray
    i1_roi: np.ndarray
    roi_bbox: Tuple[int, int, int, int]
    i2_sigma_est: float
    i3_denoised: np.ndarray
    noise_tier: str
    i4_enhanced: np.ndarray
    i5_final: np.ndarray


class MRIProcessor:
    """Transparent 6-stage MRI preprocessing pipeline (I0 -> I5)."""

    def __init__(self, preprocess_cfg: Dict, target_size: int = 224) -> None:
        self.cfg = preprocess_cfg
        self.target_size = int(target_size)

    def process_array(self, gray_01: np.ndarray, denoiser_mode: str | None = None) -> PreprocessResult:
        """Process a normalized [0, 1] 2D grayscale image through I0 -> I5."""
        i0 = np.clip(gray_01.astype(np.float32), 0.0, 1.0)

        roi_cfg = self.cfg.get("roi_crop", {})
        if roi_cfg.get("enabled", True):
            i1, bbox = crop_brain_roi(
                i0,
                min_area_ratio=float(roi_cfg.get("min_area_ratio", 0.05)),
                pad_ratio=float(roi_cfg.get("pad_ratio", 0.05)),
                morph_kernel_size=int(roi_cfg.get("morph_kernel_size", 7)),
            )
        else:
            h, w = i0.shape
            i1, bbox = i0, (0, 0, w, h)

        est_cfg = self.cfg.get("noise_estimator", {})
        sigma_est = estimate_noise_sigma(
            i1,
            method=str(est_cfg.get("method", "mad_hh1")),
            wavelet=str(est_cfg.get("wavelet", "haar")),
        )

        den_cfg = self.cfg.get("denoiser", {})
        mode = denoiser_mode or str(den_cfg.get("mode", "adaptive_rician"))
        if mode == "adaptive_rician":
            i3, tier = adaptive_rician_denoise(i1, sigma_est, den_cfg)
        elif mode == "gaussian":
            i3, tier = gaussian_denoise(
                i1,
                ksize=int(den_cfg.get("gaussian_ksize", 5)),
                sigma=float(den_cfg.get("gaussian_sigma", 1.0)),
            )
        elif mode == "none":
            i3, tier = i1.copy(), "none"
        else:
            raise ValueError(f"Unsupported denoiser mode: {mode}")

        clahe_cfg = self.cfg.get("clahe", {})
        if clahe_cfg.get("enabled", True):
            clahe_img = apply_clahe(
                i3,
                clip_limit=float(clahe_cfg.get("clip_limit", 2.0)),
                tile_grid_size=clahe_cfg.get("tile_grid_size", [8, 8]),
            )
        else:
            clahe_img = i3

        norm_cfg = self.cfg.get("normalization", {})
        i4 = robust_percentile_normalize(
            clahe_img,
            low_p=float(norm_cfg.get("percentile_low", 0.5)),
            high_p=float(norm_cfg.get("percentile_high", 99.5)),
        )
        i5 = letterbox_resize(i4, target_size=self.target_size)

        return PreprocessResult(
            i0_gray=i0,
            i1_roi=i1,
            roi_bbox=bbox,
            i2_sigma_est=float(sigma_est),
            i3_denoised=i3,
            noise_tier=tier,
            i4_enhanced=i4,
            i5_final=i5,
        )

    def process_file(self, path: str | Path, denoiser_mode: str | None = None) -> PreprocessResult:
        """Load image file, convert cleanly to Luminance [0, 1], and run I0 -> I5."""
        with Image.open(path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        return self.process_array(gray, denoiser_mode=denoiser_mode)
