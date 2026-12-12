"""Interactive Streamlit Web Demo for NeuroGuard-SSL Binary Brain Tumor Detection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.datasets import gray_01_to_tensor
from src.evaluation.gradcam import GradCAM, get_resnet_target_layer, overlay_gradcam
from src.preprocessing.noise_simulator import add_rician_noise
from src.preprocessing.pipeline import MRIProcessor
from src.training.train_classifier import build_classifier_by_name
from src.utils.io import load_yaml


@st.cache_resource
def load_pipeline_and_model():
    base_cfg = load_yaml(ROOT / "configs" / "base.yaml")
    prep_cfg = load_yaml(ROOT / "configs" / "preprocess.yaml")
    processor = MRIProcessor(prep_cfg, target_size=int(base_cfg["image_size"]))

    ckpt_path = ROOT / base_cfg["artifacts_dir"] / "checkpoints" / "ssl_partial_finetune_best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_classifier_by_name("ssl_partial_finetune").to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    thresh = float(ckpt.get("best_threshold", 0.5))
    return processor, model, device, thresh


def main() -> None:
    st.set_page_config(page_title="NeuroGuard-SSL: MRI Tumor Detection", layout="wide")
    st.title("NeuroGuard-SSL: Brain Tumor Detection trên ảnh MRI nhiễu cao")
    st.caption("Pipeline tường minh: ROI Crop → Noise σ̂ → Adaptive Wavelet+NLM → CLAHE → Noise-Invariant SimCLR ResNet50 → Grad-CAM")

    processor, model, device, opt_thresh = load_pipeline_and_model()

    with st.sidebar:
        st.header("Cấu hình Demo & Kiểm thử Nhiễu")
        sim_rician = st.slider("Giả lập thêm nhiễu Rician (σ)", 0.0, 0.25, 0.0, 0.01)
        denoiser_mode = st.selectbox("Chế độ khử nhiễu", ["adaptive_rician", "gaussian", "none"], index=0)
        threshold = st.slider("Ngưỡng quyết định khối u", 0.10, 0.90, float(round(opt_thresh, 2)), 0.01)

    uploaded = st.file_uploader("Tải lên ảnh MRI não (.jpg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Hãy tải lên một ảnh MRI não để xem từng bước xử lý ảnh và bản đồ nhiệt Grad-CAM.")
        return

    with Image.open(uploaded) as im:
        raw_01 = np.asarray(im.convert("L"), dtype=np.float32) / 255.0

    if sim_rician > 0:
        rng = np.random.default_rng(42)
        input_01 = add_rician_noise(raw_01, sigma=sim_rician, rng=rng)
    else:
        input_01 = raw_01

    res = processor.process_array(input_01, denoiser_mode=denoiser_mode)
    x = gray_01_to_tensor(res.i5_final).unsqueeze(0).to(device)

    cam_engine = GradCAM(model, get_resnet_target_layer(model))
    cam_01, prob = cam_engine.generate(x)
    cam_engine.remove()
    overlay = overlay_gradcam(res.i5_final, cam_01)

    is_tumor = prob >= threshold
    col_res, col_meta = st.columns([2, 1])
    with col_res:
        if is_tumor:
            st.error(f"PHÁT HIỆN KHỐI U (TUMOR) — Xác suất: {prob:.2%} (Ngưỡng: {threshold:.2f})")
        else:
            st.success(f"KHÔNG PHÁT HIỆN U (NO TUMOR) — Xác suất u: {prob:.2%} (Ngưỡng: {threshold:.2f})")
    with col_meta:
        st.metric("Mức nhiễu ước lượng (σ̂)", f"{res.i2_sigma_est:.2f}", delta=res.noise_tier)

    st.subheader("Chuỗi ảnh trung gian tường minh (I0 → Grad-CAM)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.image(input_01, caption="I0: Đầu vào (kèm nhiễu nếu bật)", clamp=True, use_container_width=True)
    c2.image(res.i1_roi, caption="I1: Cắt vùng não (ROI)", clamp=True, use_container_width=True)
    c3.image(res.i3_denoised, caption=f"I3: Khử nhiễu ({res.noise_tier})", clamp=True, use_container_width=True)
    c4.image(res.i5_final, caption="I4-I5: CLAHE + Letterbox", clamp=True, use_container_width=True)
    c5.image(overlay, caption="Grad-CAM++ Overlay", use_container_width=True)


if __name__ == "__main__":
    main()
