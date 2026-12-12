"""Mô hình cho Stage 4: Majority, Custom CNN, ResNet50 nhị phân (ImageNet / SimCLR / random init).

BinaryResNet50 dùng đúng kiến trúc head của SSLBinaryClassifier ở Bước 5
(Linear 2048->256 -> ReLU -> Dropout -> Linear 256->1): tổng 24,032,833 tham số,
layer3+layer4+head = 22,587,905 tham số trainable (khớp log Bước 5).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


class MajorityClassifier:
    """Luôn trả xác suất = tỷ lệ lớp tumor trên train (ROC-AUC = 0.5 theo định nghĩa)."""
    def __init__(self):
        self.prior = 0.5

    def fit(self, labels):
        self.prior = float(np.mean(labels))
        return self

    def predict_proba(self, n: int) -> np.ndarray:
        return np.full(n, self.prior, dtype=np.float64)


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class CustomCNN(nn.Module):
    """CNN nhỏ train từ đầu (~1.2M tham số) — baseline không pretrain."""
    def __init__(self, in_ch=3, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers.append(_block(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)

    def gradcam_layer(self):
        return self.features[-1]

    def train_mode(self):
        self.train()

    def param_groups(self, lrs: dict):
        return [{"params": self.parameters(), "lr": lrs.get("all", lrs.get("head"))}]


class BinaryResNet50(nn.Module):
    STAGES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]

    def __init__(self, init: str = "imagenet", simclr_ckpt: str | Path | None = None, dropout: float = 0.3):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if init == "imagenet" else None  # simclr: ghi đè bằng ckpt
        if init == "simclr" and simclr_ckpt is None:
            raise ValueError("init='simclr' cần đường dẫn simclr_ckpt")
        self.encoder = resnet50(weights=weights)
        self.encoder.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 1))
        self.load_report = None
        if init == "simclr":
            self.load_report = load_simclr_encoder(self.encoder, simclr_ckpt)
        self.trainable = set()

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(1)

    def gradcam_layer(self):
        return self.encoder.layer4

    # ---- freezing / partial fine-tuning ----
    def set_trainable(self, stages: list[str]):
        """stages: tên các khối encoder được mở khóa ('layer3','layer4' hoặc 'all'); head luôn trainable."""
        stages = self.STAGES if "all" in stages else stages
        self.trainable = set(stages)
        for name, mod in self.encoder.named_children():
            for p in mod.parameters():
                p.requires_grad = name in self.trainable
        for p in self.head.parameters():
            p.requires_grad = True

    def train_mode(self):
        """train() nhưng giữ BatchNorm của các khối bị đóng băng ở eval (không cập nhật running stats)."""
        self.train()
        for name, mod in self.encoder.named_children():
            if name not in self.trainable:
                mod.eval()

    def param_groups(self, lrs: dict):
        groups = [{"params": list(self.head.parameters()), "lr": lrs["head"], "name": "head"}]
        for name in self.STAGES:
            if name in self.trainable:
                ps = [p for p in getattr(self.encoder, name).parameters() if p.requires_grad]
                if ps:
                    groups.append({"params": ps, "lr": lrs.get(name, lrs.get("encoder", lrs["head"] * 0.1)), "name": name})
        return groups


SSLBinaryClassifier = BinaryResNet50  # alias tương thích tên ở Bước 5


def count_params(model: nn.Module):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, tot


_PREFIXES = ("module.", "_orig_mod.", "model.", "encoder.", "backbone.", "net.", "resnet.", "online_encoder.", "f.")


def _extract_state_dict(obj):
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict):
        for k in ("encoder_state_dict", "encoder", "backbone", "model_state_dict", "state_dict", "model"):
            if k in obj and isinstance(obj[k], (dict, nn.Module)):
                return _extract_state_dict(obj[k])
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError("Không tìm thấy state_dict trong checkpoint SimCLR")


def load_simclr_encoder(encoder: nn.Module, ckpt_path: str | Path, min_match: float = 0.95) -> dict:
    """Nạp trọng số encoder SimCLR vào ResNet50 (fc=Identity), tự bóc tiền tố và bỏ projection head."""
    obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = _extract_state_dict(obj)
    target = encoder.state_dict()
    clean = {}
    for k, v in sd.items():
        kk = k
        while kk not in target:
            for p in _PREFIXES:
                if kk.startswith(p):
                    kk = kk[len(p):]
                    break
            else:
                break
        if kk in target and target[kk].shape == v.shape:
            clean[kk] = v
    match = len(clean) / len(target)
    if match < min_match:
        raise RuntimeError(f"Chỉ khớp {len(clean)}/{len(target)} tensor encoder ({match:.1%}). Kiểm tra định dạng checkpoint.")
    missing, unexpected = encoder.load_state_dict(clean, strict=False)
    return {"matched": len(clean), "total": len(target), "missing": list(missing), "unexpected": list(unexpected)}


def build_model(name: str, cfg: dict, init: str | None = None) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN()
    if name in ("supervised_resnet50", "simclr", "simclr_partial_ft", "simclr_linear_probe", "resnet50"):
        init = init or ("simclr" if name.startswith("simclr") else "imagenet")
        from src.utils.runtime import resolve
        ck = resolve(cfg["paths"]["simclr_checkpoint"]) if init == "simclr" else None
        return BinaryResNet50(init=init, simclr_ckpt=ck)
    raise KeyError(name)
