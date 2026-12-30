"""Tests for POST /predict.

Most tests use a small fake model, so they check the API logic quickly and do
not depend on the 236 MB file. The last ones run against the real model.
"""
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main

VALID = {"temp": 30.0, "wind": 15.0, "humidity": 25.0}


class FakeModel:
    """Returns a fixed fire probability and remembers the features it received."""

    def __init__(self, probability):
        self.probability = probability
        self.received = None

    def predict(self, features):
        return np.array([int(self.probability > 0.5)])

    def predict_proba(self, features):
        self.received = features
        return np.array([[1 - self.probability, self.probability]])


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel(0.8)
    monkeypatch.setattr(main, "model", model)
    return model


def test_valid_request_returns_expected_body(client, fake_model):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json() == {
        "fire_detected": True,
        "risk_percentage": "80.00%",
        "status": "High Risk",
        "recommendation": "Monitor local weather alerts",
    }


def test_features_reach_model_in_training_order_with_defaults(client, fake_model):
    client.post("/predict", json=VALID)
    assert fake_model.received.tolist() == [[30.0, 15.0, 25.0, 0.5, 0.3]]


def test_explicit_vegetation_and_soil_moisture_replace_defaults(client, fake_model):
    client.post("/predict", json={**VALID, "vegetation": 0.8, "soil_moisture": 0.1})
    assert fake_model.received.tolist() == [[30.0, 15.0, 25.0, 0.8, 0.1]]


@pytest.mark.parametrize("probability, status", [
    (0.0, "Low Risk"), (0.29, "Low Risk"), (0.31, "Moderate Risk"),
    (0.69, "Moderate Risk"), (0.71, "High Risk"), (1.0, "High Risk"),
])
def test_status_follows_risk_score(client, fake_model, probability, status):
    fake_model.probability = probability
    assert client.post("/predict", json=VALID).json()["status"] == status


@pytest.mark.parametrize("field", ["temp", "wind", "humidity"])
def test_missing_required_field_is_rejected(client, fake_model, field):
    body = {k: v for k, v in VALID.items() if k != field}
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("field, value", [
    ("temp", -60.1), ("temp", 60.1), ("temp", 303.15),  # 303.15 = Kelvin sent by mistake
    ("wind", -0.1), ("wind", 250.1),
    ("humidity", -1), ("humidity", 101),
    ("vegetation", -1.1), ("vegetation", 1.1),
    ("soil_moisture", -0.1), ("soil_moisture", 1.1),
    ("temp", "30"), ("temp", True), ("temp", None),
])
def test_invalid_value_is_rejected_before_the_model(client, fake_model, field, value):
    response = client.post("/predict", json={**VALID, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
    assert fake_model.received is None


@pytest.mark.parametrize("body", [
    {"temp": -60, "wind": 0, "humidity": 0, "vegetation": -1, "soil_moisture": 0},
    {"temp": 60, "wind": 250, "humidity": 100, "vegetation": 1, "soil_moisture": 1},
])
def test_limits_are_inclusive(client, fake_model, body):
    assert client.post("/predict", json=body).status_code == 200


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_number_is_rejected(client, fake_model, literal):
    raw = '{"temp": %s, "wind": 15, "humidity": 25}' % literal
    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_missing_model_returns_503(client, monkeypatch):
    monkeypatch.setattr(main, "model", None)
    assert client.post("/predict", json=VALID).status_code == 503


# --- real model -------------------------------------------------------------

@pytest.fixture(scope="module")
def real_model():
    try:
        return joblib.load(main.MODEL_PATH)
    except Exception:
        pytest.skip("models/fire_model.pkl is not available (run: git lfs pull)")


def test_real_model_returns_a_valid_risk(client, real_model, monkeypatch):
    monkeypatch.setattr(main, "model", real_model)
    body = client.post("/predict", json=VALID).json()
    assert 0 <= float(body["risk_percentage"].rstrip("%")) <= 100


def test_real_model_ignores_vegetation_and_soil_moisture(client, real_model, monkeypatch):
    """Documents a known limitation. It should fail, and be removed, after a
    retraining that really uses these two features."""
    monkeypatch.setattr(main, "model", real_model)
    default = client.post("/predict", json=VALID).json()
    changed = client.post("/predict", json={**VALID, "vegetation": 0.9, "soil_moisture": 0.9}).json()
    assert changed == default
