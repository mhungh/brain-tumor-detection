"""I1: Brain ROI cropping to remove thick dark margins and corner artifacts."""

from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np


def crop_brain_roi(
    gray_01: np.ndarray,
    min_area_ratio: float = 0.05,
    pad_ratio: float = 0.05,
    morph_kernel_size: int = 7,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop tightly around the brain/skull foreground using Otsu + largest component.

    Returns (cropped_float32_01, (x1, y1, x2, y2)).
    """
    h, w = gray_01.shape
    u8 = np.clip(gray_01 * 255.0, 0, 255).astype(np.uint8)

    # Mild blur before Otsu prevents corner noise spikes from distorting the mask
    blurred = cv2.GaussianBlur(u8, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num_labels <= 1:
        return gray_01, (0, 0, w, h)

    # Label 0 is background; pick largest foreground component
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = 1 + int(np.argmax(areas))
    area = int(stats[best_idx, cv2.CC_STAT_AREA])
    if area < min_area_ratio * h * w:
        return gray_01, (0, 0, w, h)

    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)

    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return gray_01, (0, 0, w, h)
    return gray_01[y1:y2, x1:x2], (x1, y1, x2, y2)
