"""I2: Automatic MRI noise level estimation on [0, 255] intensity scale."""

from __future__ import annotations

import numpy as np
import pywt


def estimate_wavelet_mad_sigma(gray_01: np.ndarray, wavelet: str = "haar") -> float:
    """Estimate noise sigma (on [0, 255] scale) using Donoho MAD on HH1 subband."""
    arr_255 = gray_01.astype(np.float32) * 255.0
    _, (_, _, hh1) = pywt.dwt2(arr_255, wavelet)
    mad = float(np.median(np.abs(hh1)))
    return mad / 0.6745


def estimate_immerkaer_sigma(gray_01: np.ndarray) -> float:
    """Estimate noise sigma (on [0, 255] scale) via Immerkaer 3x3 Laplacian operator."""
    g = gray_01.astype(np.float32) * 255.0
    h, w = g.shape
    if h < 16 or w < 16:
        return 0.0
    conv = (
        g[:-2, :-2] - 2.0 * g[:-2, 1:-1] + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2] + 4.0 * g[1:-1, 1:-1] - 2.0 * g[1:-1, 2:]
        + g[2:, :-2] - 2.0 * g[2:, 1:-1] + g[2:, 2:]
    )
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def estimate_noise_sigma(gray_01: np.ndarray, method: str = "mad_hh1", wavelet: str = "haar") -> float:
    """Blend Wavelet HH1 MAD and Immerkaer estimates for stability across JPEG/Rician noise."""
    if method == "immerkaer":
        return estimate_immerkaer_sigma(gray_01)
    if method == "mad_hh1":
        s_mad = estimate_wavelet_mad_sigma(gray_01, wavelet=wavelet)
        s_imm = estimate_immerkaer_sigma(gray_01)
        return 0.5 * (s_mad + s_imm)
    raise ValueError(f"Unknown noise estimation method: {method}")
