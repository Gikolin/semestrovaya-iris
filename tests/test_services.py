import math

import pytest

from app.domain.models import (
    InvalidCredentials,
    IrisFeatures,
    MLUnavailable,
    UserAlreadyExists,
    ValidationError,
)
from app.services.auth import AuthService
from app.services.inference import InferenceService
from app.services.prediction import PredictionService
from tests.fakes import (
    FakeHasher,
    FakeModel,
    MemoryPredictions,
    MemoryUsers,
    UnavailableClient,
)


def test_registration_and_login() -> None:
    users = MemoryUsers()
    auth = AuthService(users, FakeHasher())
    user = auth.register("  student  ", "password123")
    assert user.username == "student"
    assert user.hashed_password != "password123"
    assert auth.login("student", "password123") == user
    assert auth.get_user(user.id) == user
    assert auth.get_user(999) is None
    with pytest.raises(UserAlreadyExists):
        auth.register("student", "another-password")


@pytest.mark.parametrize(
    "username,password",
    [
        ("ab", "long-password"),
        ("bad name", "password123"),
        ("student", "short"),
        ("student", "x" * 129),
    ],
)
def test_invalid_registration(username: str, password: str) -> None:
    users = MemoryUsers()
    with pytest.raises(ValidationError):
        AuthService(users, FakeHasher()).register(username, password)
    assert not users.users


def test_invalid_credentials() -> None:
    auth = AuthService(MemoryUsers(), FakeHasher())
    auth.register("student", "password123")
    for username, password in [
        ("student", "wrong-password"),
        ("unknown", "password123"),
    ]:
        with pytest.raises(InvalidCredentials):
            auth.login(username, password)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_invalid_measurements(value: float) -> None:
    with pytest.raises(ValidationError):
        IrisFeatures(value, 3.5, 1.4, 0.2)


def test_predictions_are_saved_and_history_is_private() -> None:
    repository = MemoryPredictions()
    model = FakeModel()
    service = PredictionService(repository, model)
    features = IrisFeatures(5.1, 3.5, 1.4, 0.2)
    first = service.predict_and_save(1, features)
    service.predict_and_save(2, features)
    latest = service.predict_and_save(1, features)
    assert model.calls == [features] * 3
    assert service.get_history(1) == [latest, first]
    assert service.get_history(999) == []


def test_failed_inference_does_not_save_history() -> None:
    repository = MemoryPredictions()
    with pytest.raises(MLUnavailable):
        PredictionService(repository, UnavailableClient()).predict_and_save(
            1, IrisFeatures(5.1, 3.5, 1.4, 0.2)
        )
    assert repository.items == []


def test_inference_readiness() -> None:
    model = FakeModel()
    service = InferenceService(model)
    features = IrisFeatures(5.1, 3.5, 1.4, 0.2)
    assert service.is_ready()
    assert service.predict(features).predicted_class == "setosa"
    assert service.model_info().model_version == "1.0.0"
    model.ready = False
    assert not service.is_ready()
    with pytest.raises(MLUnavailable):
        service.predict(features)
    with pytest.raises(MLUnavailable):
        service.model_info()
    assert model.calls == [features]
