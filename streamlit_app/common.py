"""Fungsi bersama aplikasi Streamlit: config, data, model, evaluasi (dengan cache)."""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.model_selection import learning_curve, train_test_split  # noqa: E402

from src.data.data_loader import split_features_target, validate_training_frame  # noqa: E402
from src.models.model import build_model  # noqa: E402
from src.models.trainer import Trainer, compute_metrics, load_model  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
KEY_COLUMNS = ["OverallQual", "GrLivArea", "LotArea", "YearBuilt"]


def cfg() -> dict:
    return copy.deepcopy(load_config())


def model_cfg(model_name: str) -> dict:
    c = cfg()
    c["model"]["name"] = model_name
    return c


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def get_train_df() -> pd.DataFrame | None:
    path = resolve_path(cfg()["paths"]["train_data"])
    if path.exists():
        return _read_csv(str(path))
    return st.session_state.get("uploaded_train_df")


def require_train_df() -> pd.DataFrame:
    """Kembalikan train.csv; kalau tidak ada di data/raw, minta upload lalu hentikan halaman."""
    df = get_train_df()
    if df is None:
        st.warning("File `data/raw/train.csv` tidak ditemukan. Upload `train.csv` dari Kaggle "
                   "untuk melanjutkan.")
        up = st.file_uploader("Upload train.csv", type="csv", key="train_uploader")
        if up is not None:
            st.session_state["uploaded_train_df"] = pd.read_csv(up)
            st.rerun()
        st.stop()
    target = cfg()["data"]["target"]
    if target not in df.columns:
        st.error(f"Kolom target '{target}' tidak ada di data. Pastikan ini train.csv dari Kaggle.")
        st.stop()
    return df


def data_signature(df: pd.DataFrame) -> tuple:
    target = cfg()["data"]["target"]
    return (len(df), df.shape[1], float(df[target].sum()))


# --------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_saved_model():
    try:
        return load_model(cfg())
    except FileNotFoundError:
        return None


def train_and_save_default(df: pd.DataFrame) -> dict:
    trainer = Trainer(cfg())
    metrics = trainer.train(df)
    trainer.save()
    load_saved_model.clear()
    return metrics


@st.cache_resource(show_spinner=False)
def fit_and_evaluate(model_name: str, signature: tuple, _df: pd.DataFrame) -> dict:
    """Latih satu model pada split 80/20 yang sama dengan pipeline utama."""
    config = model_cfg(model_name)
    d = config["data"]
    X, y = split_features_target(_df, d["target"])
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"])
    model = build_model(config)
    model.fit(X_tr, y_tr)
    pred_tr, pred_val = model.predict(X_tr), model.predict(X_val)
    return {"name": model_name, "model": model, "y_val": y_val.to_numpy(), "pred_val": pred_val,
            "metrics": {"train": compute_metrics(y_tr, pred_tr),
                        "validation": compute_metrics(y_val, pred_val)}}


@st.cache_data(show_spinner=False)
def compute_learning_curve(model_name: str, signature: tuple, _df: pd.DataFrame):
    config = model_cfg(model_name)
    X, y = split_features_target(_df, config["data"]["target"])
    sizes, tr, va = learning_curve(
        build_model(config), X, y, train_sizes=np.linspace(0.2, 1.0, 5), cv=3,
        scoring="neg_root_mean_squared_error", shuffle=True, random_state=42, n_jobs=1)
    return sizes, -tr, -va


def feature_importance(model, top: int = 15) -> tuple[pd.Series, str]:
    fitted = model.regressor_ if hasattr(model, "regressor_") else model
    reg = fitted.named_steps["regressor"]
    names = fitted.named_steps["preprocessor"].get_feature_names_out()
    names = [re.sub(r"^(num|cat)__", "", str(n)) for n in names]
    if hasattr(reg, "feature_importances_"):
        values, label = reg.feature_importances_, "Importance"
    elif hasattr(reg, "coef_"):
        values, label = np.abs(reg.coef_), "|Koefisien| (skala log harga)"
    else:
        raise ValueError("Model ini tidak punya importance/koefisien.")
    return pd.Series(values, index=names).sort_values(ascending=False).head(top), label


# ---------------------------------------------------------- prediction
def missing_key_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in KEY_COLUMNS if c not in df.columns]


def predict_dataframe(model, df: pd.DataFrame) -> pd.DataFrame:
    """Prediksi untuk seluruh baris. Kolom Id (kalau ada) dipertahankan."""
    c = cfg()
    id_col, target = c["data"]["id_column"], c["data"]["target"]
    X = df.drop(columns=[target], errors="ignore")
    preds = np.clip(model.predict(X), 0, None).round(2)
    out = pd.DataFrame({"predicted_price": preds})
    if id_col in df.columns:
        out.insert(0, id_col, df[id_col].to_numpy())
    return out
