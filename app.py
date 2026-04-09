# app.py — Vision-XAI Streamlit Interface
# Run with:  streamlit run app.py

import os
import sys
import io
import time
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vision-XAI  |  TB Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Font ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3, h4 {
    font-family: 'Syne', sans-serif !important;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 60%, #0a1628 100%);
    color: #e2e8f0;
}

/* ── Header banner ── */
.hero-banner {
    background: linear-gradient(90deg, #1a3a5c 0%, #0f2744 50%, #162d50 100%);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 28px;
    box-shadow: 0 0 40px rgba(56,189,248,0.08);
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #f0f9ff;
    letter-spacing: -0.5px;
    margin: 0 0 4px 0;
}
.hero-subtitle {
    color: #7dd3fc;
    font-size: 1rem;
    font-weight: 300;
    margin: 0;
}

/* ── Cards ── */
.metric-card {
    background: rgba(15,39,68,0.8);
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    backdrop-filter: blur(10px);
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #38bdf8;
}
.metric-label {
    font-size: 0.8rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* ── Result box ── */
.result-box {
    border-radius: 14px;
    padding: 24px 28px;
    margin-top: 16px;
    text-align: center;
}
.result-normal {
    background: linear-gradient(135deg, #064e3b22, #065f4622);
    border: 2px solid #10b981;
}
.result-tb {
    background: linear-gradient(135deg, #7f1d1d22, #991b1b22);
    border: 2px solid #f87171;
}
.result-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0 0 4px 0;
}
.result-conf {
    font-size: 1rem;
    color: #94a3b8;
}

/* ── Progress bar ── */
.stProgress > div > div > div { background-color: #38bdf8 !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a1222 100%) !important;
    border-right: 1px solid rgba(56,189,248,0.1);
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: rgba(15,39,68,0.5) !important;
    border: 2px dashed rgba(56,189,248,0.4) !important;
    border-radius: 12px !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(90deg, #0369a1, #0284c7) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #0284c7, #0ea5e9) !important;
    box-shadow: 0 0 20px rgba(56,189,248,0.3) !important;
}

/* ── Divider ── */
hr { border-color: rgba(56,189,248,0.15) !important; }

/* ── Info boxes ── */
.info-pill {
    display: inline-block;
    background: rgba(56,189,248,0.1);
    border: 1px solid rgba(56,189,248,0.3);
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.78rem;
    color: #7dd3fc;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)


# ─── Load model (cached) ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model_cached():
    from src.model import load_model
    if not os.path.exists(config.MODEL_SAVE_PATH):
        return None, "Model not found. Please train first using:  python train.py"
    try:
        model = load_model(config.MODEL_SAVE_PATH, device="cpu")
        return model, None
    except Exception as e:
        return None, str(e)


# ─── Inference helper ─────────────────────────────────────────────────────────

def run_inference(model, pil_image: Image.Image):
    from src.gradcam import GradCAM, overlay_heatmap, get_inference_transform
    transform  = get_inference_transform()
    inp_tensor = transform(pil_image).unsqueeze(0)
    inp_tensor.requires_grad_(True)

    gradcam = GradCAM(model)
    cam, pred_class, confidence = gradcam.generate(inp_tensor)
    gradcam.remove_hooks()

    orig_arr = np.array(pil_image.resize((config.IMG_SIZE, config.IMG_SIZE)).convert("RGB"))
    overlay, heatmap = overlay_heatmap(cam, orig_arr)
    return pred_class, confidence, orig_arr, heatmap, overlay


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 12px 0 24px 0;'>
        <div style='font-size:3rem;'>🫁</div>
        <div style='font-family:Syne,sans-serif; font-size:1.2rem; font-weight:700; color:#f0f9ff;'>
            Vision-XAI
        </div>
        <div style='font-size:0.78rem; color:#7dd3fc;'>TB Detection Framework</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### About")
    st.markdown("""
    <div style='font-size:0.85rem; color:#94a3b8; line-height:1.6;'>
    Vision-XAI uses <strong style='color:#7dd3fc;'>ResNet-50</strong> with 
    Transfer Learning to detect Tuberculosis in chest X-rays.<br><br>
    <strong style='color:#7dd3fc;'>Grad-CAM</strong> highlights the exact 
    pulmonary regions driving the prediction — making AI decisions 
    transparent for clinicians.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Model Info")
    model_exists = os.path.exists(config.MODEL_SAVE_PATH)
    status_color = "#10b981" if model_exists else "#f87171"
    status_text  = "Loaded ✓" if model_exists else "Not trained yet"
    st.markdown(f"""
    <div style='font-size:0.85rem; color:#94a3b8;'>
        Status: <span style='color:{status_color}; font-weight:600;'>{status_text}</span><br>
        Architecture: <span class='info-pill'>ResNet-50</span><br>
        XAI Method: <span class='info-pill'>Grad-CAM</span><br>
        Input size: <span class='info-pill'>224 × 224</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### Quick Help")
    with st.expander("How to use"):
        st.markdown("""
        1. Upload a chest X-ray (PNG/JPG)
        2. Click **Analyse**
        3. View prediction + Grad-CAM heatmap
        4. Download the report
        """)
    with st.expander("⚠️ Disclaimer"):
        st.markdown("""
        This tool is for **research purposes only**.
        It is NOT a substitute for professional medical diagnosis.
        Always consult a qualified radiologist.
        """)


# ─── Main layout ──────────────────────────────────────────────────────────────

st.markdown("""
<div class='hero-banner'>
    <p class='hero-title'>🫁 Vision-XAI</p>
    <p class='hero-subtitle'>
        Explainable AI for Tuberculosis Detection in Chest Radiographs &nbsp;·&nbsp;
        ResNet-50 + Grad-CAM &nbsp;·&nbsp; Shenzhen Dataset
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model …"):
    model, err = load_model_cached()

if err:
    st.error(f"⚠️ {err}")
    st.info("Run `python train.py` first, then refresh this page.")
    st.stop()

# ── Upload ────────────────────────────────────────────────────────────────────
col_up, col_info = st.columns([3, 2])
with col_up:
    st.markdown("### Upload Chest X-ray")
    uploaded = st.file_uploader(
        "Drag & drop or click to upload",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed")

with col_info:
    st.markdown("### Accepted Formats")
    st.markdown("""
    <div style='font-size:0.88rem; color:#94a3b8; line-height:2;'>
        ✔ PNG, JPG, JPEG<br>
        ✔ Grayscale or RGB<br>
        ✔ Any resolution (auto-resized to 224×224)<br>
        ✔ Posterior-anterior (PA) chest views preferred
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Analysis ──────────────────────────────────────────────────────────────────
if uploaded is not None:
    pil_image = Image.open(uploaded).convert("RGB")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Uploaded Image**")
        st.image(pil_image, use_column_width=True)
        st.caption(f"Size: {pil_image.size[0]} × {pil_image.size[1]} px")

    with c2:
        analyse_btn = st.button("🔍  Analyse X-ray", use_container_width=True)

        if analyse_btn:
            with st.spinner("Running inference + generating Grad-CAM …"):
                t0 = time.time()
                pred_class, confidence, orig_arr, heatmap, overlay = run_inference(model, pil_image)
                elapsed = time.time() - t0

            label = config.CLASS_NAMES[pred_class]
            box_class = "result-tb" if pred_class == 1 else "result-normal"
            icon      = "🔴" if pred_class == 1 else "🟢"
            color     = "#f87171" if pred_class == 1 else "#10b981"

            st.markdown(f"""
            <div class='result-box {box_class}'>
                <p class='result-label' style='color:{color};'>{icon} {label}</p>
                <p class='result-conf'>Confidence: {confidence*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)

            # Confidence bar
            st.markdown(f"**Prediction confidence**")
            st.progress(int(confidence * 100))
            st.caption(f"Inference time: {elapsed:.2f}s")

            if pred_class == 1:
                st.warning("⚠️ Possible TB signs detected. Please consult a radiologist.")
            else:
                st.success("✅ No TB indicators detected. Normal chest X-ray.")

    # Grad-CAM section
    if analyse_btn:
        st.markdown("---")
        st.markdown("### Explainability — Grad-CAM Visualisation")
        st.markdown(
            "<div style='font-size:0.87rem; color:#94a3b8; margin-bottom:16px;'>"
            "Grad-CAM highlights the regions of the X-ray that most influenced "
            "the model's decision. <strong style='color:#7dd3fc;'>Warmer colors (red/yellow)</strong> "
            "indicate regions of higher importance."
            "</div>", unsafe_allow_html=True)

        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("**Original X-ray**")
            st.image(orig_arr, use_column_width=True)
        with g2:
            st.markdown("**Grad-CAM Heatmap**")
            st.image(heatmap, use_column_width=True)
        with g3:
            st.markdown("**Overlay**")
            st.image(overlay, use_column_width=True)
            st.caption("Heatmap blended over original")

        # Download overlay
        st.markdown("---")
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        st.download_button(
            label="⬇️  Download Grad-CAM Overlay",
            data=buf.getvalue(),
            file_name="gradcam_result.png",
            mime="image/png",
            use_container_width=False)

else:
    # Placeholder when nothing is uploaded
    st.markdown("""
    <div style='
        text-align:center;
        padding: 60px 20px;
        background: rgba(15,39,68,0.4);
        border: 2px dashed rgba(56,189,248,0.2);
        border-radius: 16px;
        color: #475569;
    '>
        <div style='font-size:3rem; margin-bottom:12px;'>📤</div>
        <div style='font-family:Syne,sans-serif; font-size:1.1rem;'>
            Upload a chest X-ray to begin analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; font-size:0.75rem; color:#475569; padding:12px 0;'>
    Vision-XAI — Research prototype &nbsp;|&nbsp; 
    ResNet-50 + Grad-CAM &nbsp;|&nbsp; Shenzhen TB Dataset &nbsp;|&nbsp;
    <em>Not for clinical use</em>
</div>
""", unsafe_allow_html=True)
