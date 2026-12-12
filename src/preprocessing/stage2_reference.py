"""Bản tham chiếu Stage 2 (I0->I5) độc lập, dùng cho Stress-Test & Web Demo.

Nếu bạn muốn dùng đúng pipeline đã cache ở Bước 4, đặt `preprocess_fn: "src.preprocessing.pipeline:<hàm>"`
trong configs/evaluation.yaml (xem hướng dẫn). Hàm cần có chữ ký fn(img_float01, mode) -> dict có khóa "I5".
"""
from __future__ import annotations

import importlib

import cv2
import numpy as np
import pywt
from scipy.signal import convolve2d
from skimage.restoration import denoise_wavelet, estimate_sigma

DEFAULTS = {"clahe_clip": 2.0, "clahe_grid": 8, "pclip": (0.5, 99.5), "nlm_k": 1.0, "nlm_h_min": 3.0, "nlm_h_max": 25.0,
            "gauss_sigma": 1.0, "size": 224, "roi_pad": 8}


def letterbox(img: np.ndarray, size=224) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size), dtype=img.dtype)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def roi_crop(img01: np.ndarray, pad=8) -> tuple[np.ndarray, tuple]:
    """I1: Otsu + Largest Connected Component -> bbox có padding."""
    u8 = (np.clip(img01, 0, 1) * 255).astype(np.uint8)
    blur = cv2.GaussianBlur(u8, (5, 5), 0)
    _, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return img01, (0, 0, img01.shape[1], img01.shape[0])
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    if w * h < 0.05 * img01.size:
        return img01, (0, 0, img01.shape[1], img01.shape[0])
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img01.shape[1], x + w + pad), min(img01.shape[0], y + h + pad)
    return img01[y0:y1, x0:x1], (x0, y0, x1, y1)


def immerkaer_sigma(img255: np.ndarray) -> float:
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    h, w = img255.shape
    s = np.abs(convolve2d(img255.astype(np.float64), M, mode="valid")).sum()
    return float(s * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def wavelet_sigma(img255: np.ndarray) -> float:
    """MAD của sub-band HH1 (đơn vị thang 0–255)."""
    _, (_, _, hh) = pywt.dwt2(img255.astype(np.float64), "db1")
    return float(np.median(np.abs(hh)) / 0.6745)


def adaptive_denoise(img01: np.ndarray, sigma255: float, p: dict) -> np.ndarray:
    """I3: Wavelet BayesShrink (σ̂ làm đầu vào) -> Fast NLM với h = k·σ̂ (bị chặn [h_min, h_max])."""
    s01 = max(sigma255, 0.5) / 255.0
    w = denoise_wavelet(img01.astype(np.float64), method="BayesShrink", mode="soft", sigma=s01,
                        wavelet="db2", rescale_sigma=True)
    u8 = (np.clip(w, 0, 1) * 255).astype(np.uint8)
    h = float(np.clip(p["nlm_k"] * sigma255, p["nlm_h_min"], p["nlm_h_max"]))
    return cv2.fastNlMeansDenoising(u8, None, h=h, templateWindowSize=7, searchWindowSize=21).astype(np.float32) / 255.0


def enhance(img01: np.ndarray, p: dict) -> np.ndarray:
    """I4: CLAHE -> Percentile Clipping -> Z-score -> min-max về [0,1] để lưu 8-bit."""
    u8 = (np.clip(img01, 0, 1) * 255).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=p["clahe_clip"], tileGridSize=(p["clahe_grid"],) * 2).apply(u8).astype(np.float32)
    lo, hi = np.percentile(cl, p["pclip"])
    cl = np.clip(cl, lo, hi)
    z = (cl - cl.mean()) / (cl.std() + 1e-6)
    return ((z - z.min()) / (z.max() - z.min() + 1e-6)).astype(np.float32)


def run_stage2(img01: np.ndarray, mode: str = "adaptive_rician", params: dict | None = None) -> dict:
    """mode: raw (ROI + letterbox) | gaussian (Gaussian cố định + CLAHE) | adaptive_rician (đầy đủ I0->I5)."""
    p = {**DEFAULTS, **(params or {})}
    I0 = np.clip(img01.astype(np.float32), 0, 1)
    I1, bbox = roi_crop(I0, p["roi_pad"])
    s255 = immerkaer_sigma(I1 * 255.0)
    s_wav = wavelet_sigma(I1 * 255.0)
    sigma = float(0.5 * (s255 + s_wav))
    if mode == "raw":
        I3 = I4 = I1
    elif mode == "gaussian":
        I3 = cv2.GaussianBlur(I1, (0, 0), p["gauss_sigma"])
        I4 = enhance(I3, p)
    else:
        I3 = adaptive_denoise(I1, sigma, p)
        I4 = enhance(I3, p)
    I5 = letterbox((I4 * 255).round().astype(np.uint8), p["size"])
    return {"I0": I0, "I1": I1, "bbox": bbox, "sigma_hat": sigma, "sigma_immerkaer": s255, "sigma_wavelet": s_wav,
            "I3": I3, "I4": I4, "I5": I5}


def get_preprocess_fn(spec: str | None):
    """Trả về fn(img01, mode)->dict. spec dạng 'module:function' hoặc None (bản tham chiếu)."""
    if not spec:
        return run_stage2
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)
