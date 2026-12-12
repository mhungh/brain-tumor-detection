"""PyTorch Datasets for Binary Classification, Noise-Invariant SimCLR, and Stress-Testing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.preprocessing.noise_simulator import (
    add_gaussian_noise,
    add_jpeg_artifact,
    add_motion_blur,
    add_rician_noise,
    add_salt_pepper_noise,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def gray_01_to_tensor(gray_01: np.ndarray) -> torch.Tensor:
    """Convert 2D float32 [0, 1] grayscale image into normalized 3-channel tensor."""
    t = torch.from_numpy(np.clip(gray_01, 0.0, 1.0).astype(np.float32)).unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (t - mean) / std


def _load_gray_01(path: str | Path, target_size: int = 224) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L")
        if g.size != (target_size, target_size):
            g = g.resize((target_size, target_size), Image.Resampling.BILINEAR)
        return np.asarray(g, dtype=np.float32) / 255.0


class MRIBinaryDataset(Dataset):
    """Dataset for supervised binary brain tumor detection (0=notumor, 1=tumor)."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_col: str = "proc_path",
        target_size: int = 224,
        augment: bool = False,
        preload_ram: bool = True,
    ) -> None:
        self.paths = df[img_col].tolist()
        self.labels = df["label_binary"].astype(np.float32).tolist()
        self.target_size = target_size
        self.augment = augment
        self._cache = (
            [
                np.clip(_load_gray_01(p, target_size=target_size) * 255.0, 0, 255).astype(np.uint8)
                for p in self.paths
            ]
            if preload_ram
            else None
        )

        if augment:
            self.tf = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=12,
                        translate=(0.04, 0.04),
                        scale=(0.95, 1.05),
                    ),
                    transforms.ColorJitter(brightness=0.12, contrast=0.12),
                ]
            )
        else:
            self.tf = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cache is not None:
            u8 = self._cache[idx]
            gray_01 = u8.astype(np.float32) / 255.0
        else:
            gray_01 = _load_gray_01(self.paths[idx], target_size=self.target_size)
            u8 = np.clip(gray_01 * 255.0, 0, 255).astype(np.uint8)
        if self.tf is not None:
            pil_im = Image.fromarray(u8, mode="L")
            pil_im = self.tf(pil_im)
            gray_01 = np.asarray(pil_im, dtype=np.float32) / 255.0
        x = gray_01_to_tensor(gray_01)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


class SimCLRPairDataset(Dataset):
    """Generates positive pairs (clean medical-safe view, noise-corrupted view) for SimCLR."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_col: str = "proc_path",
        ssl_cfg: Optional[Dict] = None,
        target_size: int = 224,
        seed: int = 42,
    ) -> None:
        self.paths = df[img_col].tolist()
        self.target_size = target_size
        self.cfg = ssl_cfg or {}
        self.rng = np.random.default_rng(seed)

        geo = self.cfg.get("geometric_augmentation", {})
        rot = float(geo.get("rotation_deg", 15))
        hflip = float(geo.get("hflip_prob", 0.5))
        scale = tuple(geo.get("crop_scale", [0.80, 1.0]))
        bc = float(geo.get("brightness_contrast", 0.15))

        self.geo_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(target_size, scale=scale, ratio=(0.92, 1.08)),
                transforms.RandomHorizontalFlip(p=hflip),
                transforms.RandomRotation(degrees=rot),
                transforms.ColorJitter(brightness=bc, contrast=bc),
            ]
        )
        self.noise_cfg = self.cfg.get("noise_augmentation", {})

    def __len__(self) -> int:
        return len(self.paths)

    def _apply_noise_view(self, gray_01: np.ndarray) -> np.ndarray:
        if not self.noise_cfg.get("enabled", True):
            return gray_01
        if self.rng.random() > float(self.noise_cfg.get("apply_prob", 0.85)):
            return gray_01
        s_lo, s_hi = self.noise_cfg.get("rician_sigma_range", [0.02, 0.15])
        sigma = float(self.rng.uniform(s_lo, s_hi))
        out = add_rician_noise(gray_01, sigma=sigma, rng=self.rng)
        if self.rng.random() < float(self.noise_cfg.get("blur_prob", 0.35)):
            out = add_motion_blur(out, ksize=int(self.rng.choice([3, 5])))
        if self.rng.random() < float(self.noise_cfg.get("jpeg_prob", 0.30)):
            out = add_jpeg_artifact(out, quality=int(self.rng.integers(25, 65)))
        return out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        gray_01 = _load_gray_01(self.paths[idx], target_size=self.target_size)
        pil_base = Image.fromarray(np.clip(gray_01 * 255.0, 0, 255).astype(np.uint8), mode="L")

        v1_arr = np.asarray(self.geo_tf(pil_base), dtype=np.float32) / 255.0
        v2_arr = np.asarray(self.geo_tf(pil_base), dtype=np.float32) / 255.0
        v2_arr = self._apply_noise_view(v2_arr)

        return gray_01_to_tensor(v1_arr), gray_01_to_tensor(v2_arr)


class NoiseStressDataset(Dataset):
    """Injects controlled degradation on raw MRI images, then runs chosen preprocessing."""

    def __init__(
        self,
        df: pd.DataFrame,
        processor,
        denoiser_mode: str,
        corruption_type: str,
        severity: float,
        target_size: int = 224,
        seed: int = 42,
    ) -> None:
        self.paths = df["abs_path"].tolist()
        self.labels = df["label_binary"].astype(np.float32).tolist()
        self.processor = processor
        self.denoiser_mode = denoiser_mode
        self.corruption_type = corruption_type
        self.severity = float(severity)
        self.target_size = target_size
        self.seed = seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[idx]) as im:
            gray_01 = np.asarray(im.convert("L"), dtype=np.float32) / 255.0

        rng = np.random.default_rng(self.seed + idx)
        if self.corruption_type == "rician":
            corrupted = add_rician_noise(gray_01, sigma=self.severity, rng=rng)
        elif self.corruption_type == "gaussian":
            corrupted = add_gaussian_noise(gray_01, sigma=self.severity, rng=rng)
        elif self.corruption_type == "salt_pepper":
            corrupted = add_salt_pepper_noise(gray_01, amount=self.severity, rng=rng)
        elif self.corruption_type == "motion_blur":
            corrupted = add_motion_blur(gray_01, ksize=int(self.severity))
        elif self.corruption_type == "clean":
            corrupted = gray_01
        else:
            raise ValueError(f"Unknown corruption type: {self.corruption_type}")

        if self.denoiser_mode == "raw":
            resized = cv2.resize(
                corrupted.astype(np.float32),
                (self.target_size, self.target_size),
                interpolation=cv2.INTER_AREA,
            )
            final_01 = np.clip(resized, 0.0, 1.0)
        else:
            res = self.processor.process_array(corrupted, denoiser_mode=self.denoiser_mode)
            final_01 = res.i5_final

        return gray_01_to_tensor(final_01), torch.tensor(self.labels[idx], dtype=torch.float32)
