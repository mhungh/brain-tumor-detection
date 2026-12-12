"""Grad-CAM / Grad-CAM++ tự cài (không cần thư viện ngoài) + kiểm chứng vùng tập trung giải phẫu."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAMPP:
    def __init__(self, model, target_layer=None, plus_plus=True):
        self.model = model.eval()
        self.layer = target_layer if target_layer is not None else model.gradcam_layer()
        self.pp = plus_plus
        self._a = self._g = None
        self.layer.register_forward_hook(lambda m, i, o: setattr(self, "_a", o))
        self.layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "_g", go[0]))

    def __call__(self, x: torch.Tensor, target: str = "pred") -> tuple[np.ndarray, float]:
        """x: (1,3,H,W). target: 'tumor' | 'notumor' | 'pred'. Trả (cam [H,W] trong 0..1, prob_tumor)."""
        x = x.clone().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).reshape(-1)[0]
        prob = float(torch.sigmoid(logit.detach()))
        sign = {"tumor": 1.0, "notumor": -1.0, "pred": 1.0 if prob >= 0.5 else -1.0}[target]
        (sign * logit).backward()
        A, G = self._a.detach(), self._g.detach()
        if self.pp:
            g2, g3 = G ** 2, G ** 3
            alpha = g2 / (2 * g2 + A.sum((2, 3), keepdim=True) * g3 + 1e-8)
            w = (alpha * F.relu(G)).sum((2, 3), keepdim=True)
        else:
            w = G.mean((2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, prob


def brain_mask(img_u8: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img_u8, (5, 5), 0)
    _, m = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.dilate(m, k)


def in_brain_ratio(cam: np.ndarray, img_u8: np.ndarray) -> float:
    """Tỉ lệ năng lượng CAM nằm trong vùng não (1.0 = tập trung hoàn toàn vào não, tránh viền/nền)."""
    m = brain_mask(img_u8)
    return float((cam * m).sum() / (cam.sum() + 1e-8))


def overlay(img_u8: np.ndarray, cam: np.ndarray, alpha=0.45) -> np.ndarray:
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = np.repeat(img_u8[..., None], 3, 2)
    return (base * (1 - alpha) + heat * alpha).astype(np.uint8)


def gradcam_gallery(model, cfg, preds_csv, out_dir, tau, per_group=4, seed=0):
    """Lưới ảnh TP/TN/FP/FN + thống kê in-brain ratio trên toàn bộ tập test."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from pathlib import Path
    from src.data.binary_dataset import read_gray, to_model_tensor
    device = next(model.parameters()).device
    df = pd.read_csv(preds_csv); df["pred"] = (df["prob_tumor"] >= tau).astype(int)
    cam_eng = GradCAMPP(model)
    ratios, rows = [], []
    for _, r in df.iterrows():
        img = read_gray(r["cache_path"], cfg["data"]["image_size"])
        cam, _ = cam_eng(to_model_tensor(img, cfg)[None].to(device), "tumor")
        ratios.append(in_brain_ratio(cam, img))
    df["in_brain_ratio"] = ratios
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(out_dir) / "gradcam_in_brain_ratio.csv", index=False)
    groups = {"TP": (1, 1), "TN": (0, 0), "FP": (0, 1), "FN": (1, 0)}
    fig, ax = plt.subplots(4, per_group * 2, figsize=(3 * per_group * 2 * 0.8, 12))
    for gi, (g, (yt, yp)) in enumerate(groups.items()):
        sub = df[(df.label == yt) & (df.pred == yp)]
        sub = sub.sample(min(per_group, len(sub)), random_state=seed) if len(sub) else sub
        for j in range(per_group):
            a1, a2 = ax[gi, 2 * j], ax[gi, 2 * j + 1]
            a1.axis("off"); a2.axis("off")
            if j >= len(sub):
                continue
            r = sub.iloc[j]
            img = read_gray(r["cache_path"], cfg["data"]["image_size"])
            cam, p = cam_eng(to_model_tensor(img, cfg)[None].to(device), "tumor")
            a1.imshow(img, cmap="gray"); a2.imshow(overlay(img, cam))
            a1.set_title(f"{g}  p={p:.2f}", fontsize=8); a2.set_title(f"in-brain={in_brain_ratio(cam, img):.2f}", fontsize=8)
    plt.tight_layout(); fig.savefig(Path(out_dir) / "gradcampp_gallery.png", dpi=130); plt.close(fig)
    s = {"mean_in_brain_ratio": float(df.in_brain_ratio.mean()), "median_in_brain_ratio": float(df.in_brain_ratio.median()),
         "by_label": {("tumor" if k else "notumor"): float(v) for k, v in df.groupby("label").in_brain_ratio.mean().items()},
         "n": int(len(df))}
    return s
