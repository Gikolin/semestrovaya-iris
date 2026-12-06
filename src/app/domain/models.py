from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Literal

IrisClass = Literal["setosa", "versicolor", "virginica"]
FEATURE_NAMES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
IRIS_CLASSES: tuple[IrisClass, ...] = ("setosa", "versicolor", "virginica")


class ValidationError(ValueError):
    pass


class UserAlreadyExists(Exception):
    pass


class InvalidCredentials(Exception):
    pass


class MLUnavailable(Exception):
    pass


class RepositoryError(Exception):
    pass


@dataclass(frozen=True)
class User:
    id: int
    username: str
    hashed_password: str
    created_at: datetime


@dataclass(frozen=True)
class IrisFeatures:
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

    def __post_init__(self) -> None:
        if any(not isfinite(value) or value <= 0 for value in self.as_list()):
            raise ValidationError(
                "Все размеры должны быть конечными числами больше нуля."
            )

    def as_list(self) -> list[float]:
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]

    def as_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.as_list(), strict=True))


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: IrisClass
    confidence: float
    model_version: str

    def __post_init__(self) -> None:
        if self.predicted_class not in IRIS_CLASSES:
            raise ValidationError("Неизвестный класс ириса.")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValidationError("Некорректная уверенность модели.")
        if not self.model_version:
            raise ValidationError("Не указана версия модели.")


@dataclass(frozen=True)
class Prediction:
    id: int
    user_id: int
    input_data: IrisFeatures
    prediction: PredictionResult
    created_at: datetime


@dataclass(frozen=True)
class ModelInfo:
    model_name: str
    model_version: str
    algorithm: str
    feature_names: tuple[str, ...]
    feature_types: dict[str, str]
    classes: tuple[IrisClass, ...]
    training_samples: int
