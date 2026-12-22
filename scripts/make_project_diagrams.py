"""Membuat diagram alur proyek untuk halaman portofolio (streamlit_app/assets/projects/)."""
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "streamlit_app" / "assets" / "projects"
NAVY, TEAL, GREY, BG = "#1F4E79", "#2A9D8F", "#8A97A6", "#F2F5F9"


def flow(filename, steps, accent_from=None):
    n = len(steps)
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, n * 3.0)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    for i, (title, sub) in enumerate(steps):
        x = i * 3.0 + 0.2
        color = TEAL if (accent_from is not None and i >= accent_from) else NAVY
        ax.add_patch(FancyBboxPatch((x, 0.75), 2.2, 2.4, boxstyle="round,pad=0.05,rounding_size=0.18",
                                    fc=color, ec="none"))
        ax.text(x + 1.1, 2.55, textwrap.fill(title, 13), ha="center", va="center",
                color="white", fontsize=13, fontweight="bold")
        ax.text(x + 1.1, 1.55, textwrap.fill(sub, 17), ha="center", va="center",
                color="white", fontsize=10.5)
        ax.text(x + 1.1, 0.35, str(i + 1), ha="center", va="center", color=GREY, fontsize=12)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + 2.28, 1.95), (x + 2.92, 1.95), arrowstyle="-|>",
                                         mutation_scale=22, color=GREY, lw=2))
    fig.tight_layout(pad=0.5)
    fig.savefig(OUT / filename, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    flow("house_price_diagram.png", [
        ("Data Kaggle", "train.csv, 79 fitur, target SalePrice"),
        ("Preprocessing", "imputasi, one-hot, scaling dalam sklearn Pipeline"),
        ("Training", "Ridge, Random Forest, Gradient Boosting"),
        ("MLflow", "parameter, RMSE, MAE, R2, artifact model"),
        ("FastAPI", "/predict dengan validasi Pydantic dan log JSON"),
        ("Docker Compose", "API + Prometheus + Grafana"),
    ], accent_from=4)
    flow("highway_diagram.png", [
        ("Video jalan tol", "diambil frame untuk dataset"),
        ("Anotasi", "bounding box kendaraan di Label Studio"),
        ("Training YOLOv8", "dataset train dan val hasil ekspor"),
        ("Deteksi", "kendaraan terdeteksi di setiap frame"),
        ("Garis virtual", "cek perubahan sisi garis oleh pusat kendaraan"),
        ("Hitung kendaraan", "jumlah yang melintas"),
    ], accent_from=3)
    flow("rag_diagram.png", [
        ("Wikipedia", "artikel sejarah kemerdekaan Indonesia"),
        ("Chunking", "dokumen dipecah menjadi potongan teks"),
        ("Embedding", "teks diubah menjadi vektor"),
        ("Retrieval", "potongan paling relevan untuk pertanyaan"),
        ("Gemini", "menjawab berdasarkan konteks"),
        ("Jawaban", "disertai evaluasi retrieval"),
    ], accent_from=4)
    print("selesai:", sorted(p.name for p in OUT.glob("*.png")))
