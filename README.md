Video demo: https://drive.google.com/drive/folders/1NFwV6pjqmYc42WaFx4y5q5nygl3jN1-0?usp=sharing

# House Price Prediction – MLOps End-to-End

Pipeline prediksi harga rumah (Kaggle *House Prices: Advanced Regression Techniques*) yang
modular, tercatat di MLflow, punya structured logging, API FastAPI, dan deployment Docker
dengan monitoring Prometheus + Grafana.

## Struktur proyek
```
house_price_prediction/
├── src/
│   ├── data/        data_loader.py, data_preprocessor.py
│   ├── models/      model.py, trainer.py, tracking.py (MLflow)
│   ├── utils/       config.py, logger.py (JSON logging)
│   ├── api/         main.py (FastAPI), schemas.py (Pydantic)
│   ├── train.py     entry point training
│   └── serve.py     entry point container
├── config/config.yaml
├── tests/           unit test (pytest)
├── notebooks/       EDA dan eksperimen
├── monitoring/      prometheus.yml + dashboard Grafana
├── scripts/send_traffic.py
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-api.txt
```

## 1. Setup lokal
1. Download `train.csv` dan `test.csv` dari Kaggle, taruh di `data/raw/` (tidak ikut di Git).
2. ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   pip install -r requirements.txt
   pytest
   ```

## 2. Training + MLflow
```
python -m src.train --all          # latih ridge, random_forest, gradient_boosting (3 run)
mlflow ui --backend-store-uri sqlite:///mlflow.db     # buka http://127.0.0.1:5000
```
Dicatat per run: parameter model, metrik train/validation (RMSE, MAE, R², RMSLE), artifact model + config.
Model default (`config/config.yaml` → `model.name`) disimpan ke `models_store/` untuk API.

Hasil validasi (data Kaggle, split 80/20):

| Model | RMSE | MAE | R² | RMSLE |
|---|---|---|---|---|
| gradient_boosting | 28.155 | 16.047 | 0,897 | 0,131 |
| ridge | 25.644 | 16.591 | 0,914 | 0,137 |
| random_forest | 29.772 | 17.392 | 0,884 | 0,146 |

## 3. Logging & monitoring
- Log berformat JSON (satu baris per kejadian) untuk: preprocessing, training, request HTTP, prediksi, error.
- Setiap request punya `request_id` (juga di header `x-request-id`).
- Metrik Prometheus di `GET /metrics`: jumlah & latensi request, jumlah prediksi, error, sebaran harga prediksi, CPU & memori proses.

## 4. API (FastAPI)
```
uvicorn src.api.main:app --reload       # dokumentasi interaktif: http://127.0.0.1:8000/docs
```
| Endpoint | Fungsi |
|---|---|
| `POST /predict` | prediksi satu rumah |
| `POST /predict/batch` | prediksi hingga 100 rumah |
| `GET /health` | status API & model |
| `GET /model-info` | nama model & metrik training |
| `GET /metrics` | metrik Prometheus |

Validasi input memakai Pydantic (contoh: `OverallQual` 1–10) → salah input = HTTP 422 dengan nama field.
Model belum ada = 503. Error tak terduga = 500 tanpa membocorkan detail internal.

Contoh:
```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"LotArea":8450,"OverallQual":7,"GrLivArea":1710,"YearBuilt":2003,"Neighborhood":"CollgCr"}'
```

## 5. Docker
Pastikan `data/raw/train.csv` ada, lalu:
```
docker compose up --build
```
| Service | URL | Keterangan |
|---|---|---|
| fastapi | http://localhost:8000/docs | API (melatih model otomatis saat pertama jalan) |
| monitoring | http://localhost:9090 | Prometheus (target: Status → Targets) |
| grafana | http://localhost:3000 | login `admin` / `admin`, dashboard *House Price API Monitoring* |

Bangkitkan trafik untuk demo: `python scripts/send_traffic.py --n 100`.
Hentikan: `docker compose down` (tambah `-v` untuk menghapus model di volume).

## Catatan
- Baseline: kolom dengan >50% data kosong dibuang (termasuk beberapa kolom yang "kosong" berarti "tidak ada fasilitas"); ruang perbaikan: feature engineering dan tuning.
- Di container, training tidak memakai MLflow (MLflow dipakai pada training lokal).
