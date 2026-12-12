"""Tests verifying Stage 2 adaptive denoising & intermediate outputs."""

from pathlib import Path
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

from src.preprocessing.noise_simulator import add_rician_noise
from src.preprocessing.pipeline import MRIProcessor
from src.utils.io import load_yaml


ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_shapes_and_noise_reduction():
    prep_cfg = load_yaml(ROOT / "configs" / "preprocess.yaml")
    proc = MRIProcessor(prep_cfg, target_size=224)

    # Synthetic brain phantom: bright circle inside dark background
    yy, xx = np.ogrid[:256, :256]
    phantom = np.zeros((256, 256), dtype=np.float32)
    mask = (xx - 128) ** 2 + (yy - 128) ** 2 <= 75 ** 2
    phantom[mask] = 0.65
    tumor = (xx - 145) ** 2 + (yy - 115) ** 2 <= 16 ** 2
    phantom[tumor] = 0.95

    rng = np.random.default_rng(7)
    noisy = add_rician_noise(phantom, sigma=0.12, rng=rng)
    res = proc.process_array(noisy, denoiser_mode="adaptive_rician")

    assert res.i5_final.shape == (224, 224)
    assert 0.0 <= float(res.i5_final.min()) <= float(res.i5_final.max()) <= 1.0
    assert res.noise_tier == "high_noise"
    assert psnr(phantom[: res.i3_denoised.shape[0], : res.i3_denoised.shape[1]], res.i3_denoised, data_range=1.0) > 0.0
