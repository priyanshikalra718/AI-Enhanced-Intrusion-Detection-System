# ============================================================
# STEP 5: Streamlit Web App — AI-Enhanced IDS
# Run with: streamlit run app/app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ── Path Setup ────────────────────────────────────────────────
BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR  = os.path.join(BASE_DIR, 'data')

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="AI-Enhanced IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
    }
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .attack-label {
        color: #e74c3c;
        font-weight: bold;
    }
    .normal-label {
        color: #27ae60;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ── Load Model Artifacts ──────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        model         = joblib.load(os.path.join(MODEL_DIR, 'ids_model.pkl'))
        scaler        = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        le            = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
        feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
        return model, scaler, le, feature_names, True
    except Exception as e:
        return None, None, None, None, False

model, scaler, le, feature_names, model_loaded = load_artifacts()

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/000000/shield.png", width=80)
st.sidebar.title("🛡️ AI-IDS Dashboard")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "🔍 Predict", "📊 Performance", "ℹ️ About"]
)

st.sidebar.markdown("---")
if model_loaded:
    st.sidebar.success("✅ Model Ready")
else:
    st.sidebar.error("❌ Model Not Loaded")
    st.sidebar.info("Run all 4 training scripts first")

# ════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown('<p class="main-header">🛡️ AI-Enhanced Intrusion Detection System</p>',
                unsafe_allow_html=True)
    st.markdown("*Machine Learning-based Network Intrusion Detection using CICIDS2017 Dataset*")
    st.divider()

    # Metric Cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🤖 Model",     "Random Forest")
    col2.metric("📦 Dataset",   "CICIDS2017")
    col3.metric("🔢 Features",  "78 Features")
    col4.metric("🎯 Accuracy",  "~98%")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📌 Project Overview")
        st.write("""
        This **AI-Enhanced Intrusion Detection System** uses a
        **Random Forest Classifier** trained on the CICIDS2017 benchmark
        dataset to automatically detect and classify malicious network traffic.

        The system can identify **15+ attack categories** including:
        """)
        attacks = [
            "🔴 DDoS Attack",
            "🔴 Port Scan",
            "🔴 Brute Force (SSH/FTP)",
            "🔴 Web Attacks (SQL Injection, XSS)",
            "🔴 Botnet Activity",
            "🔴 Infiltration",
            "🟢 Benign (Normal Traffic)"
        ]
        for a in attacks:
            st.write(f"   {a}")

    with col_right:
        st.subheader("🚀 How to Use")
        st.write("""
                 **Step 1 — Train the Model**
                 Run all 4 Python scripts in order:
                 1. `data_prep.py`
                 2. `feature_engineering.py`
                 3. `model_training.py`
                 4. `evaluation.py`
                 """)
 
                 