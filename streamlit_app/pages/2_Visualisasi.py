"""Halaman visualisasi: eksplorasi dataset dan performa model (interaktif)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from common import (cfg, compute_learning_curve, data_signature, feature_importance,  # noqa: E402
                    fit_and_evaluate, require_train_df)
from src.models.model import available_models  # noqa: E402

NAVY, TEAL, ORANGE = "#1F4E79", "#2A9D8F", "#E76F51"
st.set_page_config(page_title="Visualisasi Data dan Model", layout="wide")
st.title("Visualisasi Data dan Model")

df = require_train_df()
target = cfg()["data"]["target"]
id_col = cfg()["data"]["id_column"]
sig = data_signature(df)

num_cols = [c for c in df.select_dtypes("number").columns if c != id_col]
cat_cols = list(df.select_dtypes(exclude="number").columns)


def k_axis(ax, which="x"):
    """Tampilkan angka dalam ribuan (50k) supaya label sumbu tidak bertumpuk."""
    fmt = FuncFormatter(lambda v, _: f"{v / 1000:.0f}k")
    (ax.xaxis if which == "x" else ax.yaxis).set_major_formatter(fmt)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


tab_data, tab_model = st.tabs(["Dataset", "Performa Model"])

# ======================================================================= DATA
with tab_data:
    a, b, c, d = st.columns(4)
    a.metric("Baris", f"{len(df):,}")
    b.metric("Kolom", df.shape[1])
    c.metric("Kolom numerik", len(num_cols))
    d.metric("Kolom dengan data kosong", int((df.isna().sum() > 0).sum()))

    st.subheader(f"Distribusi harga ({target})")
    use_log = st.checkbox("Skala log (log1p)", value=False)
    vals = np.log1p(df[target]) if use_log else df[target]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(vals, bins=40, color=NAVY, alpha=0.9)
    ax.axvline(vals.mean(), color=ORANGE, ls="--", label=f"rata-rata {vals.mean():,.1f}")
    ax.axvline(vals.median(), color=TEAL, ls="--", label=f"median {vals.median():,.1f}")
    ax.set_xlabel(f"log1p({target})" if use_log else target)
    ax.set_ylabel("Jumlah rumah")
    ax.legend()
    show(fig)
    st.caption("Harga miring ke kanan; transformasi log membuatnya lebih simetris, itulah alasan "
               "model dilatih pada log harga.")

    st.subheader("Distribusi fitur numerik")
    feat = st.selectbox("Pilih fitur", [c for c in num_cols if c != target],
                        index=[c for c in num_cols if c != target].index("GrLivArea")
                        if "GrLivArea" in num_cols else 0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [3, 1]})
    ax1.hist(df[feat].dropna(), bins=40, color=TEAL, alpha=0.9)
    ax1.set_xlabel(feat)
    ax1.set_ylabel("Jumlah")
    ax2.boxplot(df[feat].dropna(), orientation="vertical")
    ax2.set_xticks([])
    show(fig)

    st.subheader("Korelasi antar fitur")
    top_n = st.slider("Jumlah fitur teratas (berdasarkan korelasi dengan harga)", 5, 20, 10)
    corr = df[num_cols].corr()
    top = corr[target].abs().sort_values(ascending=False).head(top_n + 1).index.tolist()
    sub = corr.loc[top, top]
    col_l, col_r = st.columns([3, 2])
    with col_l:
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(sub.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(top)), top, rotation=70, ha="right", fontsize=8)
        ax.set_yticks(range(len(top)), top, fontsize=8)
        for i in range(len(top)):
            for j in range(len(top)):
                ax.text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(sub.values[i, j]) > 0.6 else "black")
        fig.colorbar(im, ax=ax, shrink=0.8)
        show(fig)
    with col_r:
        ct = corr[target].drop(target).sort_values(key=abs, ascending=False).head(top_n)[::-1]
        fig, ax = plt.subplots(figsize=(5, 6))
        ax.barh(ct.index, ct.values, color=[TEAL if v > 0 else ORANGE for v in ct.values])
        ax.set_xlabel(f"Korelasi dengan {target}")
        ax.tick_params(axis="y", labelsize=8)
        show(fig)

    st.subheader("Hubungan fitur dengan harga")
    feat2 = st.selectbox("Pilih fitur untuk scatter plot", [c for c in num_cols if c != target],
                         index=[c for c in num_cols if c != target].index("OverallQual")
                         if "OverallQual" in num_cols else 0, key="scatter_feat")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.scatter(df[feat2], df[target], s=10, alpha=0.5, color=NAVY)
    ax.set_xlabel(feat2)
    ax.set_ylabel(target)
    show(fig)

    if cat_cols:
        st.subheader("Harga per kategori")
        cat = st.selectbox("Pilih fitur kategorikal", cat_cols,
                           index=cat_cols.index("Neighborhood") if "Neighborhood" in cat_cols else 0)
        groups = df.groupby(cat)[target].median().sort_values().index.tolist()
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.boxplot([df.loc[df[cat] == g, target].dropna() for g in groups], tick_labels=groups,
                   showfliers=False)
        ax.tick_params(axis="x", rotation=70, labelsize=8)
        ax.set_ylabel(target)
        show(fig)

    st.subheader("Data kosong (15 kolom teratas)")
    miss = (df.isna().mean() * 100).sort_values(ascending=False).head(15)
    miss = miss[miss > 0][::-1]
    if miss.empty:
        st.success("Tidak ada data kosong.")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(miss.index, miss.values, color=ORANGE)
        ax.set_xlabel("% data kosong")
        show(fig)

# ====================================================================== MODEL
with tab_model:
    chosen = st.multiselect("Pilih model yang dibandingkan", available_models(),
                            default=available_models())
    if not chosen:
        st.info("Pilih minimal satu model.")
        st.stop()

    results = {}
    with st.spinner("Melatih model (hanya sekali, setelah itu di-cache)..."):
        for name in chosen:
            results[name] = fit_and_evaluate(name, sig, df)

    st.subheader("Perbandingan metrik")
    rows = []
    for name, r in results.items():
        rows.append({"Model": name,
                     "RMSE (train)": r["metrics"]["train"]["rmse"],
                     "RMSE (validasi)": r["metrics"]["validation"]["rmse"],
                     "MAE (validasi)": r["metrics"]["validation"]["mae"],
                     "R² (validasi)": r["metrics"]["validation"]["r2"],
                     "RMSLE (validasi)": r["metrics"]["validation"]["rmsle"]})
    table = pd.DataFrame(rows).set_index("Model")
    st.dataframe(table.style.format({"RMSE (train)": "{:,.0f}", "RMSE (validasi)": "{:,.0f}",
                                     "MAE (validasi)": "{:,.0f}", "R² (validasi)": "{:.3f}",
                                     "RMSLE (validasi)": "{:.3f}"}), width="stretch")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (col, title) in zip(axes, [("RMSE (validasi)", "RMSE (lebih kecil lebih baik)"),
                                       ("MAE (validasi)", "MAE (lebih kecil lebih baik)"),
                                       ("R² (validasi)", "R² (lebih besar lebih baik)")]):
        ax.bar(table.index, table[col], color=[NAVY, TEAL, ORANGE][:len(table)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    fig.tight_layout()
    show(fig)

    st.divider()
    detail = st.selectbox("Model untuk dilihat detailnya", chosen)
    r = results[detail]
    m = r["metrics"]["validation"]
    a, b, c, d = st.columns(4)
    a.metric("RMSE", f"{m['rmse']:,.0f}")
    b.metric("MAE", f"{m['mae']:,.0f}")
    c.metric("R²", f"{m['r2']:.3f}")
    d.metric("RMSLE", f"{m['rmsle']:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Prediksi vs harga sebenarnya (validasi)**")
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.scatter(r["y_val"], r["pred_val"], s=12, alpha=0.6, color=NAVY)
        lim = [0, max(r["y_val"].max(), r["pred_val"].max()) * 1.05]
        ax.plot(lim, lim, color=ORANGE, ls="--", label="prediksi sempurna")
        ax.set_xlabel("Harga sebenarnya (USD)")
        ax.set_ylabel("Harga prediksi (USD)")
        k_axis(ax, "x")
        k_axis(ax, "y")
        ax.legend()
        show(fig)
    with right:
        st.markdown("**Sebaran residual (sebenarnya − prediksi)**")
        resid = r["y_val"] - r["pred_val"]
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.hist(resid, bins=40, color=TEAL, alpha=0.9)
        ax.axvline(0, color=ORANGE, ls="--")
        ax.set_xlabel("Residual (USD)")
        ax.set_ylabel("Jumlah rumah")
        k_axis(ax, "x")
        show(fig)

    st.markdown("**Fitur paling berpengaruh**")
    try:
        imp, label = feature_importance(r["model"], top=15)
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.barh(imp.index[::-1], imp.values[::-1], color=NAVY)
        ax.set_xlabel(label)
        ax.tick_params(axis="y", labelsize=8)
        show(fig)
    except Exception as exc:
        st.info(f"Importance tidak tersedia untuk model ini: {exc}")

    st.markdown("**Learning curve**")
    key = f"lc_{detail}"
    if st.button("Hitung learning curve", key=f"btn_{key}"):
        st.session_state[key] = True
    if st.session_state.get(key):
        with st.spinner("Menghitung (cross-validation 3 lipatan, bisa 30 sampai 60 detik)..."):
            sizes, tr, va = compute_learning_curve(detail, sig, df)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.plot(sizes, tr.mean(axis=1), "o-", color=NAVY, label="RMSE train")
        ax.plot(sizes, va.mean(axis=1), "o-", color=ORANGE, label="RMSE cross-validation")
        ax.fill_between(sizes, va.mean(axis=1) - va.std(axis=1), va.mean(axis=1) + va.std(axis=1),
                        color=ORANGE, alpha=0.15)
        ax.set_xlabel("Jumlah data latih")
        ax.set_ylabel("RMSE (USD)")
        ax.legend()
        show(fig)
        gap = va.mean(axis=1)[-1] - tr.mean(axis=1)[-1]
        st.caption(f"Selisih RMSE validasi dan train pada data penuh: {gap:,.0f}. "
                   "Selisih besar menandakan model cenderung overfit; kurva yang masih turun "
                   "menandakan tambahan data akan membantu.")
