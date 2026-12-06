import os
import secrets
import subprocess
from pathlib import Path

from sqlalchemy import URL

from app.infrastructure.config import setup_logging


def prepare_web_environment(secret_dir: Path) -> None:
    if not os.environ.get("SECRET_KEY"):
        key_path = secret_dir / "flask_secret_key"
        try:
            descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(descriptor, "w", encoding="utf-8") as key_file:
                key_file.write(secrets.token_hex(32))
        secret_key = key_path.read_text(encoding="utf-8")
        if not secret_key:
            raise ValueError("Stored session key must not be empty")
        os.environ["SECRET_KEY"] = secret_key

    password = (secret_dir / "postgres_password").read_text(encoding="utf-8")
    if not password:
        raise ValueError("Stored database password must not be empty")
    database_url = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=password,
        host=os.environ["POSTGRES_HOST"],
        port=int(os.environ["POSTGRES_PORT"]),
        database=os.environ["POSTGRES_DB"],
    )
    os.environ["DATABASE_URL"] = database_url.render_as_string(hide_password=False)


def main() -> None:
    setup_logging()
    prepare_web_environment(Path(os.environ["RUNTIME_SECRETS_DIR"]))
    subprocess.run(["uv", "run", "--no-sync", "alembic", "upgrade", "head"], check=True)
    os.execvp(
        "uv",
        [
            "uv",
            "run",
            "--no-sync",
            "gunicorn",
            "--bind",
            "0.0.0.0:5000",
            "--workers",
            "2",
            "--access-logfile",
            "-",
            "--error-logfile",
            "-",
            "app.web.app:create_app()",
        ],
    )


if __name__ == "__main__":
    main()
