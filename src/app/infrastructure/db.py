import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from typing import cast

from sqlalchemy import JSON, DateTime, ForeignKey, String, create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import ConnectionPoolEntry

from app.domain.models import (
    IrisClass,
    IrisFeatures,
    Prediction,
    PredictionResult,
    RepositoryError,
    User,
    UserAlreadyExists,
)


class Base(DeclarativeBase):
    pass


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )


class PredictionRow(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    input_data: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False)
    prediction: Mapped[dict[str, str | float]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )


def enable_sqlite_foreign_keys(
    connection: sqlite3.Connection, record: ConnectionPoolEntry
) -> None:
    connection.execute("PRAGMA foreign_keys=ON")


def create_db_engine(database_url: str) -> Engine:
    engine = create_engine(database_url, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", enable_sqlite_foreign_keys)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


def aware_datetime(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def to_user(row: UserRow) -> User:
    return User(
        row.id, row.username, row.hashed_password, aware_datetime(row.created_at)
    )


def to_prediction(row: PredictionRow) -> Prediction:
    return Prediction(
        id=row.id,
        user_id=row.user_id,
        input_data=IrisFeatures(**row.input_data),
        prediction=PredictionResult(
            predicted_class=cast(IrisClass, row.prediction["predicted_class"]),
            confidence=float(row.prediction["confidence"]),
            model_version=str(row.prediction["model_version"]),
        ),
        created_at=aware_datetime(row.created_at),
    )


class SQLAlchemyUserRepository:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_by_id(self, user_id: int) -> User | None:
        try:
            with self._sessions() as session:
                row = session.get(UserRow, user_id)
                return to_user(row) if row is not None else None
        except SQLAlchemyError as exc:
            raise RepositoryError("Не удалось получить пользователя.") from exc

    def get_by_username(self, username: str) -> User | None:
        try:
            with self._sessions() as session:
                row = session.scalar(
                    select(UserRow).where(UserRow.username == username)
                )
                return to_user(row) if row is not None else None
        except SQLAlchemyError as exc:
            raise RepositoryError("Не удалось получить пользователя.") from exc

    def create(self, username: str, hashed_password: str) -> User:
        try:
            with self._sessions.begin() as session:
                row = UserRow(username=username, hashed_password=hashed_password)
                session.add(row)
                session.flush()
                return to_user(row)
        except IntegrityError as exc:
            if self.get_by_username(username) is not None:
                raise UserAlreadyExists("Это имя уже занято.") from exc
            raise RepositoryError("Не удалось сохранить пользователя.") from exc
        except SQLAlchemyError as exc:
            raise RepositoryError("Не удалось сохранить пользователя.") from exc


class SQLAlchemyPredictionRepository:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def save(
        self, user_id: int, features: IrisFeatures, result: PredictionResult
    ) -> Prediction:
        try:
            with self._sessions.begin() as session:
                row = PredictionRow(
                    user_id=user_id,
                    input_data=features.as_dict(),
                    prediction=asdict(result),
                )
                session.add(row)
                session.flush()
                return to_prediction(row)
        except SQLAlchemyError as exc:
            raise RepositoryError("Не удалось сохранить предсказание.") from exc

    def get_by_user(self, user_id: int) -> list[Prediction]:
        try:
            with self._sessions() as session:
                rows = session.scalars(
                    select(PredictionRow)
                    .where(PredictionRow.user_id == user_id)
                    .order_by(PredictionRow.created_at.desc(), PredictionRow.id.desc())
                )
                return [to_prediction(row) for row in rows]
        except SQLAlchemyError as exc:
            raise RepositoryError("Не удалось загрузить историю.") from exc
