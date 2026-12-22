import pytest

pytest.importorskip("streamlit")

from streamlit_app.common import (data_signature, feature_importance,  # noqa: E402
                                  missing_key_columns, predict_dataframe)
from src.models.trainer import Trainer  # noqa: E402


@pytest.fixture()
def fitted(synthetic_df, config):
    cfg = {**config, "model": {**config["model"], "name": "random_forest"}}
    cfg["model"]["params"] = {**config["model"]["params"], "random_forest": {"n_estimators": 20}}
    t = Trainer(cfg)
    t.train(synthetic_df)
    return t.model


def test_predict_dataframe_keeps_id_and_ignores_target(fitted, synthetic_df):
    out = predict_dataframe(fitted, synthetic_df.head(5))
    assert list(out.columns) == ["Id", "predicted_price"]
    assert len(out) == 5 and (out.predicted_price > 0).all()


def test_predict_dataframe_with_missing_columns(fitted, synthetic_df):
    out = predict_dataframe(fitted, synthetic_df[["OverallQual", "GrLivArea"]].head(3))
    assert len(out) == 3


def test_missing_key_columns(synthetic_df):
    assert missing_key_columns(synthetic_df.drop(columns=["LotArea"])) == ["LotArea"]


def test_feature_importance_names_clean(fitted):
    imp, _ = feature_importance(fitted, top=5)
    assert len(imp) == 5 and not any(n.startswith(("num__", "cat__")) for n in imp.index)


def test_data_signature_changes_with_data(synthetic_df):
    assert data_signature(synthetic_df) != data_signature(synthetic_df.head(100))
