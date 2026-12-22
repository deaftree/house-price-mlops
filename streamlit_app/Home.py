"""Halaman utama: My Portfolio with Streamlit (tentang saya + proyek)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from common import ASSETS, ROOT  # noqa: E402

st.set_page_config(page_title="My Portfolio with Streamlit", page_icon=None, layout="wide")

st.title("My Portfolio with Streamlit")
st.write(
    "Portofolio ini berisi profil singkat saya, tiga proyek data science yang pernah saya kerjakan, "
    "halaman untuk mencoba **prediksi harga rumah** dari file CSV dengan model yang sudah dilatih, "
    "serta **visualisasi data dan performa model**. Gunakan menu di sebelah kiri untuk berpindah halaman."
)
st.divider()

# ------------------------------------------------------------------ Bagian 1
st.header("Tentang Saya")
col_photo, col_text = st.columns([1, 3])
with col_photo:
    photo = ASSETS / "profile.jpg"
    if photo.exists():
        st.image(str(photo), width="stretch")
    else:
        st.info("Taruh foto profil di `streamlit_app/assets/profile.jpg` untuk menampilkannya di sini.")
with col_text:
    st.markdown("### Irfan Pratantyo")
    st.markdown(
        "Associate Consultant di **PT Relogica Indonesia**, Jakarta, yang melayani industri padat modal. "
        "Latar belakang saya teknik mesin dan manufaktur digital, dan saya sedang memperdalam "
        "**data science dan AI/ML** untuk membawa analitik ke konteks industri dan manufaktur."
    )
    st.text("Lokasi: Jakarta, Indonesia")
    st.markdown(
        "**Pendidikan**\n"
        "- MSc Digital Design and Manufacture (Merit), University of Edinburgh, 2024 – 2025\n"
        "- BEng Teknik Mesin, Universitas Indonesia, 2016 – 2020\n"
        "- Bootcamp Data Science & AI/ML, Dibimbing.id (Batch 43)\n"
    )
    st.markdown(
        "**Keahlian**\n"
        "- Data & ML: Python, SQL, scikit-learn, YOLOv8, NLP/RAG, MLflow, FastAPI, Docker\n"
        "- Industri: implementasi ERP, digitalisasi shopfloor, lean manufacturing\n"
        "- Rekayasa: MATLAB, Autodesk Fusion 360, Abaqus FEA\n"
    )
    c1, c2, c3 = st.columns(3)
    c1.link_button("Email", "mailto:irpratantyo@gmail.com", width="stretch")
    c2.link_button("LinkedIn", "https://www.linkedin.com/in/irfanpratantyo/", width="stretch")
    c3.link_button("GitHub", "https://github.com/deaftree", width="stretch")

st.divider()

# ------------------------------------------------------------------ Bagian 2
st.header("Proyek Saya")


def project_image(slug: str):
    """Pakai screenshot asli (slug.png) kalau ada, kalau tidak pakai diagram alur."""
    for name in (f"{slug}.png", f"{slug}.jpg", f"{slug}_diagram.png"):
        p = ASSETS / "projects" / name
        if p.exists():
            return str(p)
    return None


def house_price_metrics():
    path = ROOT / "models_store" / "metrics.json"
    if path.exists():
        return json.loads(path.read_text())["validation"]
    return None


PROJECTS = [
    {
        "slug": "house_price",
        "title": "House Price Prediction: MLOps End-to-End",
        "desc": "Pipeline prediksi harga rumah (dataset Kaggle) yang siap produksi: kode modular, "
                "pelacakan eksperimen dengan MLflow, structured logging, API FastAPI dengan validasi, "
                "dan deployment Docker dengan monitoring Prometheus + Grafana.",
        "tags": ["scikit-learn", "MLflow", "FastAPI", "Docker", "Prometheus", "Grafana"],
        "detail": "Tiga model dibandingkan (Ridge, Random Forest, Gradient Boosting) dan setiap run "
                  "tercatat di MLflow. Model dilayani lewat endpoint `/predict` dengan validasi input "
                  "Pydantic, setiap request dicatat sebagai log JSON, dan metrik latensi, error, serta "
                  "CPU/memori dipantau di dashboard Grafana.",
        "link": "https://github.com/deaftree/house-price-mlops",
    },
    {
        "slug": "highway",
        "title": "Highway Traffic Monitoring dengan YOLOv8",
        "desc": "Sistem computer vision untuk mendeteksi dan menghitung kendaraan pada video jalan tol. "
                "Dataset dianotasi sendiri di Label Studio lalu dipakai melatih YOLOv8.",
        "tags": ["YOLOv8", "Label Studio", "OpenCV", "Computer Vision"],
        "detail": "Penghitungan kendaraan memakai garis virtual: sebuah kendaraan dihitung saat pusat "
                  "kotak deteksinya berpindah sisi garis. Pendekatan ini menghindari kasus tepat di atas "
                  "garis yang bisa lolos dari perkalian jarak bertanda.",
        "link": None,
    },
    {
        "slug": "rag",
        "title": "Chatbot RAG: Sejarah Kemerdekaan Indonesia",
        "desc": "Mini chatbot berbasis Retrieval-Augmented Generation yang menjawab pertanyaan sejarah "
                "kemerdekaan Indonesia dari artikel Wikipedia, dengan Gemini sebagai generator jawaban.",
        "tags": ["RAG", "Embedding", "Gemini API", "NLP"],
        "detail": "Artikel Wikipedia diunduh, dipecah menjadi potongan teks, diubah menjadi vektor, lalu "
                  "potongan yang paling relevan diambil untuk menjawab pertanyaan. Kualitas retrieval "
                  "dievaluasi dengan kata kunci yang diharapkan muncul pada hasil.",
        "link": None,
    },
]

for p in PROJECTS:
    with st.container(border=True):
        st.subheader(p["title"])
        st.write(p["desc"])
        st.caption(" • ".join(p["tags"]))
        img = project_image(p["slug"])
        if img:
            st.image(img, caption="Alur proyek", width="stretch")
        if p["slug"] == "house_price":
            m = house_price_metrics()
            if m:
                a, b, c = st.columns(3)
                a.metric("RMSE (validasi)", f"{m['rmse']:,.0f}")
                b.metric("R² (validasi)", f"{m['r2']:.3f}")
                c.metric("RMSLE (Kaggle)", f"{m['rmsle']:.3f}")
        btn_col, link_col, _ = st.columns([1, 1, 4])
        if btn_col.button("Lihat detail", key=f"btn_{p['slug']}"):
            st.session_state[f"show_{p['slug']}"] = not st.session_state.get(f"show_{p['slug']}", False)
        if p["link"]:
            link_col.link_button("Kode di GitHub", p["link"])
        if st.session_state.get(f"show_{p['slug']}", False):
            st.info(p["detail"])

st.divider()
st.caption("Coba juga halaman **Prediksi Harga** dan **Visualisasi** di menu sebelah kiri.")
