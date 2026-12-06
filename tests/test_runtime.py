import os
import secrets
from pathlib import Path

import pytest
from sqlalchemy import make_url

from app.infrastructure.runtime import prepare_web_environment


@pytest.fixture
def secret_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.setenv("POSTGRES_USER", "iris")
    monkeypatch.setenv("POSTGRES_HOST", "db")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "iris")
    monkeypatch.setenv("DATABASE_URL", "")
    (tmp_path / "postgres_password").write_text("test:@/ password", encoding="utf-8")
    return tmp_path


def test_generated_session_key_survives_restart(
    secret_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_web_environment(secret_dir)
    key = os.environ["SECRET_KEY"]
    assert len(key) == 64
    monkeypatch.delenv("SECRET_KEY")
    prepare_web_environment(secret_dir)
    assert os.environ["SECRET_KEY"] == key
    database_url = make_url(os.environ["DATABASE_URL"])
    assert database_url.password == "test:@/ password"
    assert database_url.host == "db"
    assert database_url.database == "iris"


def test_explicit_session_key_is_respected(
    secret_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv("SECRET_KEY", key)
    prepare_web_environment(secret_dir)
    assert os.environ["SECRET_KEY"] == key
    assert not (secret_dir / "flask_secret_key").exists()


def test_empty_database_password_is_rejected(secret_dir: Path) -> None:
    (secret_dir / "postgres_password").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="database password"):
        prepare_web_environment(secret_dir)
