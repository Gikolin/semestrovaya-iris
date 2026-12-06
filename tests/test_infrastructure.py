from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, inspect

from app.domain.models import (
    IrisFeatures,
    MLUnavailable,
    PredictionResult,
    RepositoryError,
    UserAlreadyExists,
)
from app.infrastructure.db import (
    SQLAlchemyPredictionRepository,
    SQLAlchemyUserRepository,
    UserRow,
    create_db_engine,
    create_session_factory,
)
from app.infrastructure.ml_client import HttpxMLApiClient


def test_migration_and_repositories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = f"sqlite:///{tmp_path / 'migration.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    engine = create_db_engine(url)
    try:
        sessions = create_session_factory(engine)
        users = SQLAlchemyUserRepository(sessions)
        predictions = SQLAlchemyPredictionRepository(sessions)
        first = users.create("first", "hash")
        second = users.create("second", "hash")
        assert users.get_by_username("first") == first
        assert users.get_by_id(first.id) == first
        assert users.get_by_id(999) is None
        with pytest.raises(UserAlreadyExists):
            users.create("first", "hash")
        features = IrisFeatures(5.1, 3.5, 1.4, 0.2)
        result = PredictionResult("setosa", 0.97, "1.0.0")
        older = predictions.save(first.id, features, result)
        newer = predictions.save(first.id, features, result)
        predictions.save(second.id, features, result)
        assert predictions.get_by_user(first.id) == [newer, older]
        with pytest.raises(RepositoryError):
            predictions.save(999, features, result)
        with sessions.begin() as session:
            session.execute(delete(UserRow).where(UserRow.id == first.id))
        assert predictions.get_by_user(first.id) == []
        assert len(predictions.get_by_user(second.id)) == 1
        command.check(config)
        command.downgrade(config, "base")
        assert "users" not in inspect(engine).get_table_names()
        assert "predictions" not in inspect(engine).get_table_names()
    finally:
        engine.dispose()


def test_http_client_sends_features() -> None:
    features = IrisFeatures(5.1, 3.5, 1.4, 0.2)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://ml-service/predict"
        assert request.method == "POST"
        assert b'"sepal_length":5.1' in request.content
        return httpx.Response(
            200,
            json={
                "predicted_class": "setosa",
                "confidence": 0.9,
                "model_version": "1.0.0",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with patch("app.infrastructure.ml_client.httpx.Client", return_value=client):
        result = HttpxMLApiClient("http://ml-service/").predict(features)
    assert result == PredictionResult("setosa", 0.9, "1.0.0")


@pytest.mark.parametrize("mode", ["timeout", "status", "json", "schema"])
def test_http_client_failure(mode: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if mode == "status":
            return httpx.Response(503)
        if mode == "json":
            return httpx.Response(200, text="not json")
        return httpx.Response(
            200,
            json={"predicted_class": "unknown", "confidence": 3, "model_version": ""},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with patch("app.infrastructure.ml_client.httpx.Client", return_value=client):
        with pytest.raises(MLUnavailable):
            HttpxMLApiClient("http://ml-service").predict(
                IrisFeatures(5.1, 3.5, 1.4, 0.2)
            )
