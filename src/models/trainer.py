"""Logika training, evaluasi, dan penyimpanan model."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.data.data_loader import split_features_target, validate_training_frame
from src.models.model import build_model
from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    y_pred = np.clip(y_pred, 0, None)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        # metrik resmi Kaggle: RMSE pada log harga
        "rmsle": float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))),
    }


class Trainer:
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.metrics: dict[str, dict[str, float]] = {}

    def train(self, df: pd.DataFrame) -> dict[str, dict[str, float]]:
        data_cfg = self.config["data"]
        validate_training_frame(df, data_cfg["target"])
        X, y = split_features_target(df, data_cfg["target"])
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=data_cfg["test_size"], random_state=data_cfg["random_state"])
        logger.info("training_started", extra={
            "stage": "train", "model": self.config["model"]["name"],
            "n_train": len(X_tr), "n_val": len(X_val)})

        self.model = build_model(self.config)
        t0 = time.perf_counter()
        self.model.fit(X_tr, y_tr)
        duration = time.perf_counter() - t0

        self.metrics = {
            "train": compute_metrics(y_tr, self.model.predict(X_tr)),
            "validation": compute_metrics(y_val, self.model.predict(X_val)),
        }
        logger.info("training_finished", extra={
            "stage": "train", "duration_sec": round(duration, 3),
            **{f"val_{k}": round(v, 4) for k, v in self.metrics["validation"].items()}})
        return self.metrics

    def save(self) -> Path:
        if self.model is None:
            raise RuntimeError("Model belum dilatih.")
        paths = self.config["paths"]
        model_path = resolve_path(paths["model_dir"]) / paths["model_file"]
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        metrics_path = resolve_path(paths["metrics_file"])
        metrics_path.write_text(json.dumps(self.metrics, indent=2))
        logger.info("model_saved", extra={"stage": "save", "path": str(model_path)})
        return model_path


def load_model(config: dict):
    paths = config["paths"]
    model_path = resolve_path(paths["model_dir"]) / paths["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model belum ada di {model_path}. Jalankan training dulu.")
    return joblib.load(model_path)
