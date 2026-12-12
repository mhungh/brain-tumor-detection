"""MRI degradation & noise simulator (Rician, Gaussian, Salt-Pepper, Motion Blur, JPEG)."""

from __future__ import annotations

import cv2
import numpy as np


def add_rician_noise(
    img_01: np.ndarray, sigma: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Simulate magnitude MRI Rician noise: sqrt((I + n1)^2 + n2^2)."""
    if sigma <= 0:
        return img_01.copy()
    g = rng if rng is not None else np.random.default_rng()
    n1 = g.normal(0.0, sigma, size=img_01.shape).astype(np.float32)
    n2 = g.normal(0.0, sigma, size=img_01.shape).astype(np.float32)
    noisy = np.sqrt(np.square(img_01 + n1) + np.square(n2))
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def add_gaussian_noise(
    img_01: np.ndarray, sigma: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Simulate additive white Gaussian noise."""
    if sigma <= 0:
        return img_01.copy()
    g = rng if rng is not None else np.random.default_rng()
    noise = g.normal(0.0, sigma, size=img_01.shape).astype(np.float32)
    return np.clip(img_01 + noise, 0.0, 1.0).astype(np.float32)


def add_salt_pepper_noise(
    img_01: np.ndarray, amount: float = 0.03, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Simulate impulse salt-and-pepper noise."""
    if amount <= 0:
        return img_01.copy()
    g = rng if rng is not None else np.random.default_rng()
    out = img_01.copy()
    probs = g.random(img_01.shape)
    out[probs < amount / 2.0] = 0.0
    out[probs > 1.0 - amount / 2.0] = 1.0
    return out


def add_motion_blur(img_01: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Simulate mild patient motion blur during MRI acquisition."""
    k = max(3, ksize | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    blurred = cv2.filter2D(img_01.astype(np.float32), -1, kernel)
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def add_jpeg_artifact(img_01: np.ndarray, quality: int = 35) -> np.ndarray:
    """Simulate lossy JPEG recompression degradation."""
    u8 = np.clip(img_01 * 255.0, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_01
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return dec.astype(np.float32) / 255.0
