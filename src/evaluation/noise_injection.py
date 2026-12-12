"""Tiêm nhiễu cho Stress-Test (ảnh float [0,1]): Rician, Gaussian, Salt-Pepper, Motion Blur."""
from __future__ import annotations

import cv2
import numpy as np


def rician(img, sigma, rng):
    return np.clip(np.sqrt((img + rng.normal(0, sigma, img.shape)) ** 2 + rng.normal(0, sigma, img.shape) ** 2), 0, 1).astype(np.float32)


def gaussian(img, sigma, rng):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 1).astype(np.float32)


def salt_pepper(img, amount, rng):
    out = img.copy()
    r = rng.random(img.shape)
    out[r < amount / 2] = 0.0
    out[r > 1 - amount / 2] = 1.0
    return out.astype(np.float32)


def motion_blur(img, ksize, rng):
    ksize = int(ksize)
    ang = float(rng.uniform(0, 180))
    k = np.zeros((ksize, ksize), np.float32)
    k[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5), ang, 1.0)
    k = cv2.warpAffine(k, M, (ksize, ksize))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)


NOISES = {"rician": rician, "gaussian": gaussian, "salt_pepper": salt_pepper, "motion_blur": motion_blur}


def add_noise(img01: np.ndarray, kind: str, level: float, seed: int = 0) -> np.ndarray:
    if kind == "clean" or level == 0:
        return img01.astype(np.float32)
    return NOISES[kind](img01.astype(np.float32), level, np.random.default_rng(seed))
