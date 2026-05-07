import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUT_TOTAL = os.path.join(BASE_DIR, "output", "visitor_total")
OUTPUT_TIME = os.path.join(BASE_DIR, "output", "visitor_time")
OUTPUT_ML = os.path.join(BASE_DIR, "output", "ml_visitor")

st.set_page_config(page_title="Retail Big Data", layout="wide")
st.title("Smart Retail Visitor Prediction System")

# Validasi ketersediaan data (mencegah UI crash jika pipeline belum jalan)
if not (os.path.exists(OUTPUT_TOTAL) and os.path.exists(OUTPUT_TIME) and os.path.exists(OUTPUT_ML)):
    st.error("Data Parquet tidak ditemukan. Jalankan `python pipeline.py` di terminal terlebih dahulu.")
    st.stop()

# Load Data Parquet
pd_total = pd.read_parquet(OUTPUT_TOTAL)
pd_time = pd.read_parquet(OUTPUT_TIME)
pd_ml = pd.read_parquet(OUTPUT_ML)

pd_time['time_start'] = pd_time['window'].apply(lambda x: x['start'])
# If parquet returned epoch nanos as integers, convert to pandas datetime
try:
    pd_time['time_start'] = pd.to_datetime(pd_time['time_start'], unit='ns')
except Exception:
    # fallback: if already datetime-like, keep as is
    pd_time['time_start'] = pd_time['time_start']
pd_time = pd_time.sort_values('time_start')

# UI Komponen
st.sidebar.header("Pusat Kendali")
selected_zone = st.sidebar.selectbox("Filter Zona:", pd_total['zone'].unique())

total_visitors = pd_total[pd_total['zone'] == selected_zone]['total_visitors'].values[0]
st.metric(label=f"Total Pengunjung: {selected_zone}", value=int(total_visitors))

fig = px.line(pd_time[pd_time['zone'] == selected_zone], x='time_start', y='visitor_count', 
              title=f"Tren Kepadatan (15 Menit) - {selected_zone}", markers=True)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("Prediksi Kepadatan Pengunjung (AI Forecasting)")

# Model Training Data (Linear Regression)
model = LinearRegression()
model.fit(pd_ml[['hour']], pd_ml['visitor_count'])

target_hour = st.slider("Jam Operasional (0-23):", 0, 23, 12)
prediction = model.predict([[target_hour]])

st.success(f"Estimasi jumlah pengunjung retail pada jam {target_hour}:00 adalah **{int(prediction[0])} jiwa**.")