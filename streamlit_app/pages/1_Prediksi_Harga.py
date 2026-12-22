"""Halaman prediksi: upload CSV -> tekan tombol -> hasil prediksi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from common import (cfg, get_train_df, load_saved_model, missing_key_columns,  # noqa: E402
                    predict_dataframe, resolve_path, train_and_save_default)
from src.models.trainer import compute_metrics  # noqa: E402

st.set_page_config(page_title="Prediksi Harga Rumah", layout="wide")
st.title("Prediksi Harga Rumah")
st.write("Upload file CSV berisi data rumah (format kolom sama dengan `test.csv` Kaggle), lalu tekan "
         "tombol untuk menjalankan pipeline prediksi dengan model yang sudah dilatih.")

config = cfg()
model = load_saved_model()

# ---- model belum ada: tawarkan melatih
if model is None:
    st.warning("Model belum ditemukan di `models_store/`. Latih dulu (sekitar 10 detik).")
    train_df = get_train_df()
    if train_df is None:
        st.error("`data/raw/train.csv` juga tidak ada. Taruh train.csv dari Kaggle di folder itu, "
                 "atau latih lewat `python -m src.train`.")
    elif st.button("Latih model sekarang", type="primary"):
        with st.spinner("Melatih model..."):
            metrics = train_and_save_default(train_df)
        st.success(f"Selesai. R² validasi: {metrics['validation']['r2']:.3f}")
        st.rerun()
    st.stop()

st.caption(f"Model aktif: **{config['model']['name']}**")

# ---- input data
sample_path = resolve_path(config["paths"]["test_data"])
uploaded = st.file_uploader("Upload file CSV", type="csv")
use_sample = False
if sample_path.exists():
    use_sample = st.checkbox("Atau pakai contoh: 50 baris pertama test.csv", value=False)

df = None
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"File tidak bisa dibaca sebagai CSV: {exc}")
elif use_sample:
    df = pd.read_csv(sample_path).head(50)

if df is None:
    st.info("Belum ada data. Upload CSV atau centang contoh di atas.")
    st.stop()
if df.empty:
    st.error("File CSV kosong.")
    st.stop()

st.subheader("Pratinjau data")
st.write(f"{len(df):,} baris, {df.shape[1]} kolom")
st.dataframe(df.head(10), width="stretch")

missing = missing_key_columns(df)
if missing:
    st.warning("Kolom penting tidak ada: " + ", ".join(f"`{c}`" for c in missing) +
               ". Prediksi tetap dijalankan, tapi kurang akurat.")

# ---- tombol pipeline prediksi
if st.button("Jalankan prediksi", type="primary"):
    try:
        with st.spinner("Menjalankan pipeline prediksi..."):
            st.session_state["pred_result"] = predict_dataframe(model, df)
            st.session_state["pred_source"] = df
    except Exception as exc:
        st.session_state.pop("pred_result", None)
        st.error(f"Prediksi gagal. Periksa isi dan tipe data kolom. Detail: {exc}")

result = st.session_state.get("pred_result")
source = st.session_state.get("pred_source")
if result is not None and source is not None and len(result) == len(df):
    st.subheader("Hasil prediksi")
    a, b, c, d = st.columns(4)
    a.metric("Jumlah rumah", f"{len(result):,}")
    b.metric("Rata-rata", f"${result.predicted_price.mean():,.0f}")
    c.metric("Termurah", f"${result.predicted_price.min():,.0f}")
    d.metric("Termahal", f"${result.predicted_price.max():,.0f}")

    left, right = st.columns([1, 1])
    with left:
        st.dataframe(result.style.format({"predicted_price": "${:,.2f}"}), width="stretch",
                     height=360)
        st.download_button("Unduh hasil (CSV)", result.to_csv(index=False).encode(),
                           file_name="hasil_prediksi.csv", mime="text/csv")
    with right:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(result.predicted_price, bins=25, color="#1F4E79", alpha=0.9)
        ax.set_xlabel("Harga prediksi (USD)")
        ax.set_ylabel("Jumlah rumah")
        ax.set_title("Sebaran harga prediksi")
        st.pyplot(fig)
        plt.close(fig)

    target = config["data"]["target"]
    if target in source.columns:
        st.subheader("Perbandingan dengan harga sebenarnya")
        m = compute_metrics(source[target], result.predicted_price.to_numpy())
        a, b, c = st.columns(3)
        a.metric("RMSE", f"{m['rmse']:,.0f}")
        b.metric("MAE", f"{m['mae']:,.0f}")
        c.metric("R²", f"{m['r2']:.3f}")
