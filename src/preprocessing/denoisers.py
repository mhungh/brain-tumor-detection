"""I3: Adaptive Rician-aware edge-preserving denoising (Wavelet BayesShrink + Fast NLM)."""

from __future__ import annotations

from typing import Dict, Tuple
import cv2
import numpy as np
import pywt


def _wavelet_bayesshrink(img_255: np.ndarray, sigma_255: float, wavelet: str = "sym4", level: int = 2) -> np.ndarray:
    """Apply 2D Wavelet soft thresholding using BayesShrink per detail subband."""
    coeffs = pywt.wavedec2(img_255, wavelet=wavelet, level=level)
    noise_var = max(sigma_255 ** 2, 1e-6)
    new_coeffs = [coeffs[0]]
    for detail_tuple in coeffs[1:]:
        shrunk = []
        for subband in detail_tuple:
            sub_var = float(np.mean(subband ** 2))
            sig_std = np.sqrt(max(sub_var - noise_var, 0.0))
            if sig_std < 1e-6:
                thresh = float(np.max(np.abs(subband)))
            else:
                thresh = noise_var / sig_std
            shrunk.append(pywt.threshold(subband, value=thresh, mode="soft"))
        new_coeffs.append(tuple(shrunk))
    rec = pywt.waverec2(new_coeffs, wavelet=wavelet)
    return rec[: img_255.shape[0], : img_255.shape[1]]


def _rician_bias_correction(img_255: np.ndarray, sigma_255: float) -> np.ndarray:
    """First-order Rician second-moment debiasing: sqrt(max(I^2 - 2*sigma^2, 0))."""
    sq = np.square(np.maximum(img_255, 0.0)) - 2.0 * (sigma_255 ** 2)
    return np.sqrt(np.maximum(sq, 0.0))


def adaptive_rician_denoise(
    gray_01: np.ndarray,
    sigma_est: float,
    cfg: Dict,
) -> Tuple[np.ndarray, str]:
    """Select denoising intensity adaptively from estimated noise sigma (on [0, 255] scale).

    Returns (denoised_float32_01, tier_label).
    """
    low_t = float(cfg.get("low_sigma_thresh", 1.0))
    high_t = float(cfg.get("high_sigma_thresh", 3.0))
    patch_size = int(cfg.get("nlm_patch_size", 5))
    patch_dist = int(cfg.get("nlm_patch_distance", 6))
    wavelet_family = str(cfg.get("wavelet_family", "sym4"))

    img_255 = np.clip(gray_01 * 255.0, 0.0, 255.0).astype(np.float32)

    if sigma_est < low_t:
        tier = "low_noise"
        h_param = max(1.5, sigma_est * float(cfg.get("nlm_h_scale_low", 0.55)) * 4.0)
        denoised_u8 = cv2.fastNlMeansDenoising(
            img_255.astype(np.uint8),
            None,
            h=float(min(h_param, 6.0)),
            templateWindowSize=patch_size,
            searchWindowSize=2 * patch_dist + 1,
        )
        return denoised_u8.astype(np.float32) / 255.0, tier

    if sigma_est < high_t:
        tier = "medium_noise"
        wav = _wavelet_bayesshrink(img_255, sigma_est, wavelet=wavelet_family, level=1)
        wav_u8 = np.clip(wav, 0.0, 255.0).astype(np.uint8)
        h_param = max(4.0, min(14.0, sigma_est * float(cfg.get("nlm_h_scale_mid", 0.85)) * 3.5))
        denoised_u8 = cv2.fastNlMeansDenoising(
            wav_u8,
            None,
            h=float(h_param),
            templateWindowSize=patch_size,
            searchWindowSize=2 * patch_dist + 1,
        )
        return denoised_u8.astype(np.float32) / 255.0, tier

    # High-noise tier: Rician bias correction + 2-level Wavelet BayesShrink + strong NLM
    tier = "high_noise"
    debiased = _rician_bias_correction(img_255, min(sigma_est, 25.0))
    wav = _wavelet_bayesshrink(debiased, sigma_est * 0.9, wavelet=wavelet_family, level=2)
    wav_u8 = np.clip(wav, 0.0, 255.0).astype(np.uint8)
    h_param = max(10.0, min(26.0, sigma_est * float(cfg.get("nlm_h_scale_high", 1.10)) * 1.4))
    denoised_u8 = cv2.fastNlMeansDenoising(
        wav_u8,
        None,
        h=float(h_param),
        templateWindowSize=patch_size,
        searchWindowSize=2 * patch_dist + 3,
    )
    return denoised_u8.astype(np.float32) / 255.0, tier


def gaussian_denoise(gray_01: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> Tuple[np.ndarray, str]:
    """Baseline Gaussian filter for ablation comparison."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    out = cv2.GaussianBlur(gray_01.astype(np.float32), (k, k), sigmaX=sigma)
    return np.clip(out, 0.0, 1.0), "gaussian_baseline"
