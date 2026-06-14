"""
Streamlit inference app for AuraShield deepfake audio detector.

Usage:
    streamlit run app.py
"""

import os
import tempfile
import streamlit as st
import torch

from src.config import MODEL_PATHS, FIXED_THRESHOLD
from src.model import load_ensemble_models
from src.inference import predict, get_confidence_score


# === Page Config ===
st.set_page_config(
    page_title="AuraShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🛡️ AuraShield — Deepfake Audio Detector")
st.caption("3-seed LFCC ensemble · Test EER 10.73% · Accuracy 89.2% · Macro-F1 0.892")

# === Load Models (cached) ===
@st.cache_resource
def load_models():
    """Load the 3-seed ensemble (cached)."""
    try:
        return load_ensemble_models(MODEL_PATHS)
    except Exception as e:
        st.error(f"❌ Could not load models. Check that model files exist:\n{MODEL_PATHS}\n\nError: {e}")
        st.stop()


models = load_models()

# === UI Layout ===
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📤 Upload Audio Clip")
    uploaded_file = st.file_uploader(
        "Upload an audio clip (.wav / .flac / .mp3)",
        type=["wav", "flac", "mp3"],
        help="Recommended: .wav or .flac for best compatibility"
    )

with col2:
    st.subheader("⚙️ Settings")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.0,
        max_value=1.0,
        value=FIXED_THRESHOLD,
        step=0.01,
        help=f"Default: {FIXED_THRESHOLD} (prior-median)"
    )

# === Inference ===
if uploaded_file:
    st.audio(uploaded_file, format="audio/wav")
    
    if st.button("🔍 Analyze", type="primary", use_container_width=True):
        with st.spinner("🔄 Analyzing audio..."):
            # Save temp file
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1]
            ) as tmp:
                tmp.write(uploaded_file.read())
                temp_path = tmp.name
            
            try:
                # Run inference
                label, p_fake, per_model_scores = predict(temp_path, models, threshold)
                confidence = get_confidence_score(p_fake, threshold)
                
                # Display results
                st.divider()
                
                if "FAKE" in label:
                    st.error(f"### 🚨 {label}", icon="🤖")
                else:
                    st.success(f"### ✅ {label}", icon="👤")
                
                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Verdict confidence",
                        f"{confidence * 100:.1f}%",
                        help="How confident the model is in its prediction"
                    )
                with col2:
                    st.metric(
                        "P(fake)",
                        f"{p_fake:.4f}",
                        help=f"Ensemble prediction (threshold={threshold:.3f})"
                    )
                with col3:
                    st.metric(
                        "Decision boundary",
                        f"{threshold:.3f}",
                        help="Threshold for fake/real classification"
                    )
                
                # Confidence bar
                st.progress(float(confidence))
                
                # Per-model breakdown
                with st.expander("📊 Per-model scores"):
                    for i, score in enumerate(per_model_scores):
                        st.write(f"**Seed {i}:** {score:.4f}")
                
            except Exception as e:
                st.error(f"❌ Inference failed: {e}")
            finally:
                # Cleanup
                os.unlink(temp_path)

# === Model Performance ===
st.divider()
with st.expander("📈 Model Performance (test set)"):
    assets_dir = "assets"
    confusion_path = os.path.join(assets_dir, "confusion_matrix.png")
    
    if os.path.exists(confusion_path):
        st.image(confusion_path, caption="Confusion Matrix on FoR test set")
    else:
        st.info(f"📋 Confusion matrix not found at `{confusion_path}`")

# === About ===
with st.expander("ℹ️ About AuraShield"):
    st.markdown("""
    ### Architecture
    **AuraShield** uses a 3-seed ensemble of CNNs trained on **LFCC** (Linear Frequency Cepstral Coefficients)
    features to detect AI-generated (deepfake) audio vs. genuine human speech.
    
    **Why LFCC?**
    - Captures fine high-frequency spectral detail where synthesis artefacts live
    - Significantly better generalization than self-supervised models across datasets
    
    **Key design decisions:**
    1. **No data leakage** — strict train/val/test split; duration/loudness cues removed
    2. **Preprocessing** — silence trim + tile + fixed 4s + peak normalize
    3. **Ensemble** — 3 seeds → EER drops from 12.2% to 10.73%
    4. **Threshold-free EER** — holds regardless of operating point
    
    ### Metrics (FoR test set)
    | Metric | Target | Achieved |
    |--------|--------|----------|
    | Accuracy | ≥80% | **89.2%** ✅ |
    | Equal Error Rate | ≤12% | **10.73%** ✅ |
    | Macro-F1 | ≥0.80 | **0.892** ✅ |
    | Real-class accuracy | ≥75% | **90.2%** ✅ |
    | Fake-class accuracy | ≥75% | **88.4%** ✅ |
    """)
