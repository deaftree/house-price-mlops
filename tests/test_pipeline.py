import pandas as pd
import pytest

from src.data.data_loader import DataLoadError, load_csv, validate_training_frame
from src.data.data_preprocessor import build_preprocessor
from src.models.model import build_model, build_regressor
from src.models.trainer import Trainer, compute_metrics


def test_load_csv_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError):
        load_csv(tmp_path / "nope.csv")


def test_validate_rejects_missing_target(synthetic_df):
    with pytest.raises(DataLoadError):
        validate_training_frame(synthetic_df.drop(columns=["SalePrice"]), "SalePrice")


def test_preprocessor_drops_empty_cols_and_id(synthetic_df, config):
    X = synthetic_df.drop(columns=["SalePrice"])
    pre = build_preprocessor(config["data"])
    out = pre.fit_transform(X)
    cleaner = pre.named_steps["cleaner"]
    assert "PoolQC" in cleaner.dropped_columns_
    assert "Id" not in cleaner.feature_columns_
    assert out.shape[0] == len(X)
    assert not pd.DataFrame(out).isna().any().any()


def test_preprocessor_handles_missing_columns_at_inference(synthetic_df, config):
    X = synthetic_df.drop(columns=["SalePrice"])
    pre = build_preprocessor(config["data"]).fit(X)
    out = pre.transform(X[["OverallQual", "GrLivArea"]].head(2))  # kolom lain hilang
    assert out.shape[0] == 2


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_regressor("xgboost_ajaib")


@pytest.mark.parametrize("name", ["ridge", "random_forest", "gradient_boosting"])
def test_trainer_end_to_end(synthetic_df, config, name):
    cfg = {**config, "model": {**config["model"], "name": name}}
    cfg["model"]["params"] = {**config["model"]["params"],
                              "random_forest": {"n_estimators": 20},
                              "gradient_boosting": {"n_estimators": 50}}
    metrics = Trainer(cfg).train(synthetic_df)
    assert metrics["validation"]["r2"] > 0.5
    assert set(metrics["validation"]) == {"rmse", "mae", "r2", "rmsle"}


def test_compute_metrics_perfect():
    m = compute_metrics(pd.Series([100.0, 200.0]), pd.Series([100.0, 200.0]).values)
    assert m["rmse"] == 0 and m["r2"] == 1


def test_model_dir_env_override(monkeypatch, tmp_path):
    from src.utils.config import load_config
    monkeypatch.setenv("HP_MODEL_DIR", str(tmp_path / "m"))
    cfg = load_config()
    assert cfg["paths"]["model_dir"] == str(tmp_path / "m")
    assert cfg["paths"]["metrics_file"].endswith("metrics.json")
    monkeypatch.delenv("HP_MODEL_DIR")
    assert load_config()["paths"]["model_dir"] == "models_store"  # config asli tidak berubah
