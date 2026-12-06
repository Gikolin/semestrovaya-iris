from typing import Protocol

from app.domain.models import (
    IrisFeatures,
    ModelInfo,
    Prediction,
    PredictionResult,
    User,
)


class UserRepository(Protocol):
    def get_by_id(self, user_id: int) -> User | None: ...

    def get_by_username(self, username: str) -> User | None: ...

    def create(self, username: str, hashed_password: str) -> User: ...


class PredictionRepository(Protocol):
    def save(
        self, user_id: int, features: IrisFeatures, result: PredictionResult
    ) -> Prediction: ...

    def get_by_user(self, user_id: int) -> list[Prediction]: ...


class PasswordHasher(Protocol):
    def hash(self, password: str) -> str: ...

    def verify(self, hashed_password: str, password: str) -> bool: ...


class MLApiClient(Protocol):
    def predict(self, features: IrisFeatures) -> PredictionResult: ...


class MLModel(Protocol):
    def predict(self, features: IrisFeatures) -> PredictionResult: ...

    def model_info(self) -> ModelInfo: ...

    def is_ready(self) -> bool: ...
