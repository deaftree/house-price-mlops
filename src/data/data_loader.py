"""Utilitas loading & validasi data mentah."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoadError(Exception):
    """Dilempar saat data gagal dimuat / tidak valid."""


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataLoadError(
            f"File data tidak ditemukan: {path}. Download train.csv dari Kaggle "
            "dan taruh di data/raw/."
        )
    df = pd.read_csv(path)
    logger.info("data_loaded", extra={"stage": "load", "path": str(path),
                                      "rows": len(df), "cols": df.shape[1]})
    return df


def validate_training_frame(df: pd.DataFrame, target: str) -> None:
    if target not in df.columns:
        raise DataLoadError(f"Kolom target '{target}' tidak ada di data.")
    if df[target].isna().any():
        raise DataLoadError(f"Kolom target '{target}' mengandung nilai kosong.")
    if (df[target] <= 0).any():
        raise DataLoadError(f"Kolom target '{target}' harus bernilai positif.")
    if len(df) < 20:
        raise DataLoadError("Data terlalu sedikit untuk training (<20 baris).")


def split_features_target(df: pd.DataFrame, target: str):
    return df.drop(columns=[target]), df[target]
