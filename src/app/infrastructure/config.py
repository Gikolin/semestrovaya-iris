import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )


@dataclass(frozen=True)
class WebSettings:
    database_url: str
    secret_key: str
    ml_api_url: str
    cookie_secure: bool

    @classmethod
    def from_env(cls) -> "WebSettings":
        load_dotenv()
        secret_key = os.environ["SECRET_KEY"]
        if not secret_key:
            raise ValueError("SECRET_KEY must not be empty")
        return cls(
            database_url=os.environ["DATABASE_URL"],
            secret_key=secret_key,
            ml_api_url=os.environ["ML_API_URL"],
            cookie_secure=os.environ.get("SESSION_COOKIE_SECURE", "false").lower()
            == "true",
        )


def model_directory() -> Path:
    load_dotenv()
    return Path(os.environ["MODEL_DIR"])
