from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.services.inference import InferenceService
from tests.fakes import FakeModel


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(InferenceService(FakeModel()))) as client:
        yield client


def test_health_and_model_info(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "ready": True}
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_name"] == "Iris classifier"
    assert response.json()["model_version"] == "1.0.0"
    assert response.json()["classes"] == ["setosa", "versicolor", "virginica"]
    assert len(response.json()["feature_names"]) == 4
    assert response.json()["feature_types"] == {
        "sepal_length": "float",
        "sepal_width": "float",
        "petal_length": "float",
        "petal_width": "float",
    }


def test_predict(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )
    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": "setosa",
        "confidence": 0.97,
        "model_version": "1.0.0",
    }


@pytest.mark.parametrize(
    "value", ["0", "-1", '"text"', "null", "NaN", "Infinity", "1e309"]
)
def test_invalid_features(client: TestClient, value: str) -> None:
    response = client.post(
        "/predict",
        content='{"sepal_length":'
        + value
        + ',"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_missing_features(client: TestClient) -> None:
    assert client.post("/predict", json={}).status_code == 422


def test_model_not_ready() -> None:
    model = FakeModel()
    model.ready = False
    with TestClient(create_app(InferenceService(model))) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/model-info").status_code == 503
        assert (
            client.post(
                "/predict",
                json={
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
            ).status_code
            == 503
        )


def test_real_model_startup_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    data = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    with TestClient(create_app()) as client:
        assert client.get("/model-info").json()["feature_types"] == {
            name: "float" for name in data
        }
        response = client.post("/predict", json=data)
        assert response.status_code == 200
        assert response.json()["predicted_class"] == "setosa"
        assert 0 <= response.json()["confidence"] <= 1
        result = response.json()
        assert (
            client.post("/predict", json={**data, "sepal_length": 1e300}).status_code
            == 422
        )
    model_file = tmp_path / "iris_model.joblib"
    saved_time = model_file.stat().st_mtime_ns
    with TestClient(create_app()) as client:
        assert client.post("/predict", json=data).json() == result
    assert model_file.stat().st_mtime_ns == saved_time
