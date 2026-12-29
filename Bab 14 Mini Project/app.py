import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Prediksi Cuaca", page_icon="🌦️")
st.title("🌦️ Aplikasi Prediksi Cuaca")
st.write("Masukkan kondisi atmosfer untuk memprediksi jenis cuaca.")

MODEL_PATH = "weather_model.joblib"

if not os.path.exists(MODEL_PATH):
    st.error("File weather_model.joblib tidak ditemukan. Jalankan notebook training terlebih dahulu.")
    st.stop()

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]

with st.form("weather_form"):
    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input("Temperature", value=25.0, help="Satuan mengikuti dataset.")
        humidity = st.number_input("Humidity", min_value=0, max_value=150, value=70)
        wind_speed = st.number_input("Wind Speed", min_value=0.0, value=5.0)
        precipitation = st.number_input("Precipitation (%)", min_value=0.0, max_value=200.0, value=20.0)
        cloud_cover = st.selectbox("Cloud Cover", ["clear", "cloudy", "overcast", "partly cloudy"])

    with col2:
        pressure = st.number_input("Atmospheric Pressure", value=1010.0)
        uv_index = st.number_input("UV Index", min_value=0, max_value=30, value=5)
        season = st.selectbox("Season", ["Autumn", "Spring", "Summer", "Winter"])
        visibility = st.number_input("Visibility (km)", min_value=0.0, value=8.0)
        location = st.selectbox("Location", ["coastal", "inland", "mountain"])

    submitted = st.form_submit_button("Prediksi Cuaca")

if submitted:
    input_data = pd.DataFrame([{
        "Temperature": temperature,
        "Humidity": humidity,
        "Wind Speed": wind_speed,
        "Precipitation (%)": precipitation,
        "Cloud Cover": cloud_cover,
        "Atmospheric Pressure": pressure,
        "UV Index": uv_index,
        "Season": season,
        "Visibility (km)": visibility,
        "Location": location
    }])

    # Pastikan urutan kolom sama seperti saat training
    input_data = input_data[artifact["feature_columns"]]
    prediction = model.predict(input_data)[0]

    st.success(f"Prediksi jenis cuaca: **{prediction}**")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        probability_df = pd.DataFrame({
            "Jenis Cuaca": model.classes_,
            "Probabilitas": probabilities
        }).sort_values("Probabilitas", ascending=False)
        st.subheader("Probabilitas Prediksi")
        st.bar_chart(probability_df.set_index("Jenis Cuaca"))
    st.caption("Prediksi berdasarkan pola pada dataset pelatihan; bukan prakiraan cuaca resmi atau data meteorologi real-time.")
