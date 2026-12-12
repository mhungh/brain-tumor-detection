"""I4-I5: CLAHE local contrast enhancement, robust normalization, and letterbox resize."""

from __future__ import annotations

from typing import Sequence, Tuple
import cv2
import numpy as np


def apply_clahe(
    gray_01: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Sequence[int] = (8, 8),
) -> np.ndarray:
    """Enhance local tissue contrast via CLAHE without amplifying flat background noise."""
    u8 = np.clip(gray_01 * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    enhanced = clahe.apply(u8)
    return enhanced.astype(np.float32) / 255.0


def robust_percentile_normalize(
    gray_01: np.ndarray,
    low_p: float = 0.5,
    high_p: float = 99.5,
) -> np.ndarray:
    """Clip extreme outlier pixels and rescale smoothly to [0, 1]."""
    lo = float(np.percentile(gray_01, low_p))
    hi = float(np.percentile(gray_01, high_p))
    if hi - lo < 1e-6:
        return np.clip(gray_01, 0.0, 1.0).astype(np.float32)
    out = (gray_01 - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def letterbox_resize(gray_01: np.ndarray, target_size: int = 224) -> np.ndarray:
    """Resize preserving aspect ratio with centered black padding to (target_size, target_size)."""
    h, w = gray_01.shape
    scale = target_size / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray_01.astype(np.float32), (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = np.clip(resized, 0.0, 1.0)
    return canvas
