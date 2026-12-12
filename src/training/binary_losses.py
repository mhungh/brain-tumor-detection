"""Loss cho bài toán nhị phân mất cân bằng (lớp dương = tumor)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float | None = None):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * target + (1 - p) * (1 - target)
        loss = (1 - pt) ** self.gamma * bce
        if self.alpha is not None:
            loss = (self.alpha * target + (1 - self.alpha) * (1 - target)) * loss
        return loss.mean()


def build_loss(loss_cfg: dict, train_labels, device) -> tuple[nn.Module, dict]:
    import numpy as np
    y = np.asarray(train_labels)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    info = {"n_tumor": n_pos, "n_notumor": n_neg}
    if loss_cfg.get("type", "weighted_bce") == "focal":
        a = loss_cfg.get("focal_alpha", "auto")
        alpha = n_neg / max(n_pos + n_neg, 1) if a == "auto" else (None if a is None else float(a))
        info.update(type="focal", gamma=loss_cfg.get("focal_gamma", 2.0), alpha=alpha)
        return FocalLossWithLogits(loss_cfg.get("focal_gamma", 2.0), alpha), info
    pw = loss_cfg.get("pos_weight", "auto")
    pw = n_neg / max(n_pos, 1) if pw == "auto" else float(pw)
    info.update(type="weighted_bce", pos_weight=pw)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device)), info
