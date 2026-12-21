"""Pipeline preprocessing: cleaning kolom + imputasi + encoding + scaling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ColumnCleaner(BaseEstimator, TransformerMixin):
    """Membersihkan kolom mentah, dipelajari saat fit:
    - buang kolom id
    - buang kolom dengan proporsi missing > threshold
    - ubah kolom numerik-kategori (mis. MSSubClass) menjadi string
    - saat transform: pastikan kolom sama dengan saat training (kolom hilang -> NaN)
    """

    def __init__(self, id_column="Id", missing_threshold=0.5, categorical_numeric_cols=()):
        self.id_column = id_column
        self.missing_threshold = missing_threshold
        self.categorical_numeric_cols = categorical_numeric_cols

    def fit(self, X: pd.DataFrame, y=None):
        X = X.drop(columns=[self.id_column], errors="ignore")
        miss = X.isna().mean()
        self.dropped_columns_ = miss[miss > self.missing_threshold].index.tolist()
        self.feature_columns_ = [c for c in X.columns if c not in self.dropped_columns_]
        logger.info("preprocessing_fit", extra={
            "stage": "preprocess", "n_input_cols": X.shape[1],
            "dropped_columns": self.dropped_columns_,
            "n_kept_cols": len(self.feature_columns_)})
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.drop(columns=[self.id_column], errors="ignore").copy()
        X = X.reindex(columns=self.feature_columns_)
        for col in self.categorical_numeric_cols:
            if col in X.columns:
                X[col] = X[col].astype("object").where(X[col].isna(), X[col].astype(str))
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_columns_)


def build_preprocessor(data_cfg: dict) -> Pipeline:
    """Susun pipeline preprocessing dari config."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    encoder = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([
        ("cleaner", ColumnCleaner(
            id_column=data_cfg["id_column"],
            missing_threshold=data_cfg["missing_threshold"],
            categorical_numeric_cols=tuple(data_cfg["categorical_numeric_cols"]),
        )),
        ("encoder", encoder),
    ])
