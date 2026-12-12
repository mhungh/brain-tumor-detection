"""Noise-Invariant SimCLR architecture and NT-Xent contrastive loss."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SimCLRResNet50(nn.Module):
    """ResNet50 encoder + 2-layer MLP projection head for SimCLR SSL pretraining."""

    def __init__(
        self,
        imagenet_init: bool = True,
        hidden_dim: int = 512,
        projection_dim: int = 128,
    ) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if imagenet_init else None
        backbone = models.resnet50(weights=weights)
        self.feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone

        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy Loss for SimCLR."""

    def __init__(self, temperature: float = 0.2) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        b = z1.size(0)
        z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
        sim = torch.matmul(z, z.T) / self.temperature

        # Mask self-similarity on diagonal without in-place float16 overflow
        mask = torch.eye(2 * b, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, -1e4)

        positives_1 = torch.arange(b, 2 * b, device=z.device)
        positives_2 = torch.arange(0, b, device=z.device)
        targets = torch.cat([positives_1, positives_2], dim=0)
        return F.cross_entropy(sim, targets)
