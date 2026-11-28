from pathlib import Path

import mlflow
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
import pytest

from Api.app import app

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.pkl"
SAMPLE_HOUSE = {
    "bathrooms": 2.5,
    "sqft_living": 1800,
    "waterfront": 0,
    "view": 0,
    "grade": 7,
    "yr_built": 1990,
    "zipcode": 98103,
    "lat": 47.67,
    "long": -122.34,
    "sqft_living15": 1800,
}


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_MODEL_PATH", str(MODEL_PATH))
    monkeypatch.setenv("MLFLOW_MODEL_VERSION", "ci")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    with TestClient(app) as client:
        yield client, tracking_uri


def test_homepage_serves_english_dark_mode(api_client):
    client, _ = api_client

    response = client.get("/")

    assert response.status_code == 200
    assert 'lang="en"' in response.text
    assert "color-scheme: dark" in response.text
    assert "HomeValue" in response.text


def test_prediction_is_validated_and_logged_to_mlflow(api_client):
    client, tracking_uri = api_client

    response = client.post("/predict", json=SAMPLE_HOUSE)

    assert response.status_code == 200
    prediction = response.json()
    assert prediction["predicted_price"] > 0
    assert prediction["model_version"] == "ci"

    run = MlflowClient(tracking_uri=tracking_uri).get_run(prediction["mlflow_run_id"])
    assert run.data.metrics["predicted_price"] == prediction["predicted_price"]
    assert run.data.params["sqft_living"] == "1800"

    invalid_response = client.post(
        "/predict",
        json={**SAMPLE_HOUSE, "unexpected_feature": 1},
    )
    assert invalid_response.status_code == 422
