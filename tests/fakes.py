from datetime import UTC, datetime

from app.domain.models import (
    FEATURE_NAMES,
    IRIS_CLASSES,
    IrisFeatures,
    MLUnavailable,
    ModelInfo,
    Prediction,
    PredictionResult,
    User,
    UserAlreadyExists,
)


class MemoryUsers:
    def __init__(self) -> None:
        self.users: dict[int, User] = {}

    def get_by_id(self, user_id: int) -> User | None:
        return self.users.get(user_id)

    def get_by_username(self, username: str) -> User | None:
        return next((u for u in self.users.values() if u.username == username), None)

    def create(self, username: str, hashed_password: str) -> User:
        if self.get_by_username(username) is not None:
            raise UserAlreadyExists
        user = User(len(self.users) + 1, username, hashed_password, datetime.now(UTC))
        self.users[user.id] = user
        return user


class FakeHasher:
    def hash(self, password: str) -> str:
        return f"hashed:{password}"

    def verify(self, hashed_password: str, password: str) -> bool:
        return hashed_password == self.hash(password)


class MemoryPredictions:
    def __init__(self) -> None:
        self.items: list[Prediction] = []

    def save(
        self, user_id: int, features: IrisFeatures, result: PredictionResult
    ) -> Prediction:
        prediction = Prediction(
            len(self.items) + 1, user_id, features, result, datetime.now(UTC)
        )
        self.items.append(prediction)
        return prediction

    def get_by_user(self, user_id: int) -> list[Prediction]:
        return [item for item in reversed(self.items) if item.user_id == user_id]


class FakeModel:
    def __init__(self) -> None:
        self.ready = True
        self.calls: list[IrisFeatures] = []

    def predict(self, features: IrisFeatures) -> PredictionResult:
        self.calls.append(features)
        return PredictionResult("setosa", 0.97, "1.0.0")

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            model_name="Iris classifier",
            model_version="1.0.0",
            algorithm="test model",
            feature_names=FEATURE_NAMES,
            feature_types={name: "float" for name in FEATURE_NAMES},
            classes=IRIS_CLASSES,
            training_samples=150,
        )

    def is_ready(self) -> bool:
        return self.ready


class UnavailableClient:
    def predict(self, features: IrisFeatures) -> PredictionResult:
        raise MLUnavailable("Сервис предсказаний временно недоступен.")
