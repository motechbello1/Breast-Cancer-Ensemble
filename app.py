import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import cv2
import os
from PIL import Image

st.set_page_config(page_title="Breast Cancer AI Dashboard", layout="wide")

# ==========================================
# 
# ==========================================
URL_EFF = "https://github.com/motechbello1/breast-cancer-ensemble/releases/download/v1.0/EfficientNet_FULL.keras"
URL_DENSE = "https://github.com/motechbello1/breast-cancer-ensemble/releases/download/v1.0/DenseNet_FULL.keras"
URL_RES = "https://github.com/motechbello1/breast-cancer-ensemble/releases/download/v1.0/ResNet_FULL.keras"
# ==========================================

@st.cache_resource
def load_system():
    st.sidebar.info("Downloading models... This takes a minute on the first run.")
    
    # Download files from GitHub Releases
    path_eff = tf.keras.utils.get_file('EfficientNet_FULL.keras', URL_EFF)
    path_dense = tf.keras.utils.get_file('DenseNet_FULL.keras', URL_DENSE)
    path_res = tf.keras.utils.get_file('ResNet_FULL.keras', URL_RES)
    
    # Load Models
    m1 = tf.keras.models.load_model(path_eff)
    m2 = tf.keras.models.load_model(path_dense)
    m3 = tf.keras.models.load_model(path_res)
    
    # Load Meta-Learner (this reads from your main GitHub repo folder)
    meta = joblib.load('meta_learner.pkl')
    
    return m1, m2, m3, meta

try:
    m1, m2, m3, meta = load_system()
    st.sidebar.success("✅ AI Ensemble Ready")
except Exception as e:
    st.sidebar.error("🚨 Error loading models. Check the download URLs.")
    st.sidebar.write(e)

# Security Gate
def is_valid_slide(img_np):
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    avg_sat = np.mean(hsv[:,:,1])
    return 30 < avg_sat < 200 

st.title("🔬 Hybrid Stacked Ensemble Diagnostic System")
st.write("Supporting Breast Cancer Diagnosis through Deep Learning")

file = st.file_uploader("Upload Histopathology Slide (PNG/JPG)", type=['png', 'jpg', 'jpeg'])

if file:
    img = Image.open(file).convert('RGB')
    img_np = np.array(img)
    st.image(img, caption="Patient Sample", width=400)

    if not is_valid_slide(img_np):
        st.error("🚨 INVALID INPUT: The uploaded image does not appear to be an H&E stained histopathology slide.")
    else:
        # Preprocessing
        resized = cv2.resize(img_np, (224, 224)) / 255.0
        batch = np.expand_dims(resized, axis=0)

        with st.spinner("Ensemble Analysis in Progress..."):
            # Base Model Predictions
            p1 = m1.predict(batch)[0][0]
            p2 = m2.predict(batch)[0][0]
            p3 = m3.predict(batch)[0][0]
            
            # Meta-Learner Consensus
            features = np.array([[p1, p2, p3]])
            confidence = meta.predict_proba(features)[0][1]
            
            # Thresholding
            label = "MALIGNANT" if confidence > 0.5 else "BENIGN"
            color = "red" if label == "MALIGNANT" else "green"
            
            # Display Results
            st.markdown(f"### Diagnosis Prediction: :{color}[{label}]")
            st.write(f"Ensemble Confidence: {max(confidence, 1-confidence)*100:.2f}%")

