"""Downstream binary classifier built on top of SimCLR ResNet50 encoder."""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn


class SSLBinaryClassifier(nn.Module):
    """Attaches a binary classification head to a pretrained ResNet50 encoder."""

    def __init__(self, encoder: nn.Module, feat_dim: int = 2048, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        return self.head(feats).squeeze(-1)


def set_encoder_trainable_layers(
    model: SSLBinaryClassifier, unfreeze_layers: Sequence[str] = ()
) -> None:
    """Freeze entire encoder, then unfreeze only specified top ResNet blocks (e.g. layer3, layer4)."""
    for param in model.encoder.parameters():
        param.requires_grad = False

    for name, module in model.encoder.named_children():
        if name in unfreeze_layers:
            for param in module.parameters():
                param.requires_grad = True

    for param in model.head.parameters():
        param.requires_grad = True
