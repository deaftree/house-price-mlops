import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.models.trainer import Trainer

VALID = {"LotArea": 8450, "OverallQual": 7, "GrLivArea": 1710, "YearBuilt": 2003,
         "Neighborhood": "CollgCr"}


@pytest.fixture()
def trained_model(synthetic_df, config):
    cfg = {**config, "model": {**config["model"], "name": "ridge"}}
    t = Trainer(cfg)
    t.train(synthetic_df)
    return t.model


@pytest.fixture()
def client(config, trained_model):
    with TestClient(create_app(config, model=trained_model)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_ok_returns_price_and_request_id(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_price"] > 0 and body["request_id"]
    assert r.headers["x-request-id"] == body["request_id"]


def test_predict_accepts_extra_kaggle_columns(client):
    r = client.post("/predict", json={**VALID, "KitchenQual": "Gd", "1stFlrSF": 856})
    assert r.status_code == 200


def test_validation_error_is_422_with_field_names(client):
    r = client.post("/predict", json={**VALID, "OverallQual": 99})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error"
    assert body["detail"][0]["field"] == "OverallQual"


def test_missing_required_field_422(client):
    bad = {k: v for k, v in VALID.items() if k != "GrLivArea"}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"houses": [VALID, {**VALID, "OverallQual": 3}]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert r.json()["predictions"][0] > r.json()["predictions"][1]


def test_empty_batch_422(client):
    assert client.post("/predict/batch", json={"houses": []}).status_code == 422


def test_no_model_returns_503(config):
    with TestClient(create_app({**config, "paths": {**config["paths"],
                    "model_dir": "does_not_exist"}}, model=None)) as c:
        assert c.get("/health").json()["model_loaded"] is False
        r = c.post("/predict", json=VALID)
        assert r.status_code == 503 and r.json()["error"].startswith("Model belum")


def test_metrics_endpoint_counts_requests(client):
    client.post("/predict", json=VALID)
    text = client.get("/metrics").text
    assert "http_requests_total" in text and "predictions_total" in text
    assert "http_request_duration_seconds" in text


def test_unknown_route_404_json(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.json()["error"]
