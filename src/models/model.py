"""Arsitektur model: preprocessing + regressor (+ transformasi log target)."""
from __future__ import annotations

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data.data_preprocessor import build_preprocessor

_REGRESSORS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def available_models() -> list[str]:
    return sorted(_REGRESSORS)


def build_regressor(name: str, params: dict | None = None):
    if name not in _REGRESSORS:
        raise ValueError(f"Model '{name}' tidak dikenal. Pilihan: {available_models()}")
    params = dict(params or {})
    if name in ("random_forest", "gradient_boosting"):
        params.setdefault("random_state", 42)
    return _REGRESSORS[name](**params)


def build_model(config: dict):
    """Bangun estimator lengkap: raw DataFrame -> harga (skala asli)."""
    model_cfg = config["model"]
    name = model_cfg["name"]
    params = model_cfg["params"].get(name, {})
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(config["data"])),
        ("regressor", build_regressor(name, params)),
    ])
    if model_cfg.get("log_target", True):
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe
