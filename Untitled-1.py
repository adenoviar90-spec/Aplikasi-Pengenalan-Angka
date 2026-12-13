import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from sklearn.datasets import load_digits

st.set_page_config(page_title="Prediksi Digit (0-9)", layout="centered")
st.title("Aplikasi Klasifikasi Digit (Keras)")
st.write("Model dilatih menggunakan dataset `load_digits` (64 fitur) dan `StandardScaler`.")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("model_digits.keras")
    scaler = joblib.load("scaler_digits.joblib")
    return model, scaler

model, scaler = load_assets()

mode = st.radio("Pilih metode input:", ["Upload Gambar Angka", "Uji Sampel Dataset Digits"])

x_input = None

if mode == "Upload Gambar Angka":
    uploaded_file = st.file_uploader("Unggah gambar (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("L").resize((8, 8))
        st.image(img, caption="Gambar resized 8x8 (Grayscale)", width=150)
        # Skala 0-16 menyerupai rentang piksel load_digits
        arr = (np.array(img, dtype=np.float32) / 255.0) * 16.0
        x_input = arr.reshape(1, 64)
else:
    digits = load_digits()
    idx = st.slider("Pilih indeks sampel (0 - 1796)", 0, len(digits.data) - 1, 0)
    st.write(f"Label asli sampel: **{digits.target[idx]}**")
    st.image(digits.images[idx] / 16.0, caption=f"Sampel #{idx}", width=150)
    x_input = digits.data[idx].reshape(1, 64)

if x_input is not None and st.button("Prediksi Angka"):
    x_scaled = scaler.transform(x_input)
    probs = model.predict(x_scaled, verbose=0)[0]
    pred_class = int(np.argmax(probs))
    confidence = float(np.max(probs)) * 100

    st.success(f"Hasil Prediksi: **{pred_class}** (Keyakinan: {confidence:.2f}%)")
    st.bar_chart(probs)