import re
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from flask import Flask
from flask.testing import FlaskClient
from sqlalchemy import select
from sqlalchemy.engine import Engine

from app.infrastructure.config import WebSettings
from app.infrastructure.db import Base, UserRow, create_session_factory
from app.web.app import create_app
from tests.fakes import FakeModel, UnavailableClient


@pytest.fixture
def web_app(tmp_path: Path) -> Iterator[Flask]:
    settings = WebSettings(
        f"sqlite:///{tmp_path / 'test.db'}",
        secrets.token_hex(32),
        "http://unused",
        False,
    )
    application = create_app(settings, FakeModel())
    application.config["TESTING"] = True
    engine = cast(Engine, application.extensions["db_engine"])
    Base.metadata.create_all(engine)
    yield application
    engine.dispose()


def csrf_token(client: FlaskClient, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200
    match = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', response.text)
    assert match is not None
    return match.group(1)


def register_and_login(client: FlaskClient, username: str = "student") -> None:
    response = client.post(
        "/register",
        data={
            "csrf_token": csrf_token(client, "/register"),
            "username": username,
            "password": "password123",
        },
    )
    assert response.status_code == 302
    response = client.post(
        "/login",
        data={
            "csrf_token": csrf_token(client, "/login"),
            "username": username,
            "password": "password123",
        },
    )
    assert response.status_code == 302
    assert response.location is not None
    assert response.location.endswith("/predict")


def submit_prediction(client: FlaskClient, value: str = "5.1") -> int:
    return client.post(
        "/predict",
        data={
            "csrf_token": csrf_token(client, "/predict"),
            "sepal_length": value,
            "sepal_width": "3.5",
            "petal_length": "1.4",
            "petal_width": "0.2",
        },
    ).status_code


def test_registration_login_prediction_history_logout(web_app: Flask) -> None:
    client = web_app.test_client()
    register_and_login(client)
    engine = cast(Engine, web_app.extensions["db_engine"])
    with create_session_factory(engine)() as session:
        user = session.scalar(select(UserRow))
        assert user is not None
        assert user.hashed_password != "password123"
        assert user.hashed_password.startswith("scrypt:")
    assert submit_prediction(client) == 200
    history = client.get("/history")
    assert "setosa" in history.text
    assert "97.0%" in history.text
    assert "1.0.0" in history.text
    token = csrf_token(client, "/predict")
    assert client.post("/logout", data={"csrf_token": token}).status_code == 302
    assert client.get("/history").status_code == 302


def test_history_is_private(web_app: Flask) -> None:
    first = web_app.test_client()
    second = web_app.test_client()
    register_and_login(first, "first_student")
    assert submit_prediction(first) == 200
    register_and_login(second, "second_student")
    assert "setosa" not in second.get("/history").text
    assert "пока нет" in second.get("/history").text


@pytest.mark.parametrize("path", ["/predict", "/history"])
def test_protected_pages(web_app: Flask, path: str) -> None:
    response = web_app.test_client().get(path)
    assert response.status_code == 302
    assert response.location is not None
    assert response.location.endswith("/login")


@pytest.mark.parametrize("path", ["/register", "/login", "/predict", "/logout"])
def test_csrf_required(web_app: Flask, path: str) -> None:
    assert web_app.test_client().post(path, data={}).status_code == 400


def test_wrong_login_and_duplicate_registration(web_app: Flask) -> None:
    client = web_app.test_client()
    register_and_login(client)
    duplicate = client.post(
        "/register",
        data={
            "csrf_token": csrf_token(client, "/register"),
            "username": "student",
            "password": "password123",
        },
    )
    assert "Это имя уже занято" in duplicate.text
    other = web_app.test_client()
    response = other.post(
        "/login",
        data={
            "csrf_token": csrf_token(other, "/login"),
            "username": "student",
            "password": "wrong-password",
        },
    )
    assert "Неверное имя" in response.text
    assert other.get("/history").status_code == 302


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "text", ""])
def test_invalid_prediction_is_not_saved(web_app: Flask, value: str) -> None:
    client = web_app.test_client()
    register_and_login(client)
    assert submit_prediction(client, value) in (200, 400)
    assert "пока нет" in client.get("/history").text


def test_unavailable_ml_service(web_app: Flask) -> None:
    engine = cast(Engine, web_app.extensions["db_engine"])
    settings = WebSettings(
        str(engine.url), secrets.token_hex(32), "http://unused", False
    )
    application = create_app(settings, UnavailableClient())
    application.config["TESTING"] = True
    try:
        client = application.test_client()
        register_and_login(client)
        assert submit_prediction(client) == 503
        assert "пока нет" in client.get("/history").text
    finally:
        cast(Engine, application.extensions["db_engine"]).dispose()


def test_logout_is_post_only(web_app: Flask) -> None:
    assert web_app.test_client().get("/logout").status_code == 405
