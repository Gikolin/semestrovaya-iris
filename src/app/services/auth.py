import logging
import re

from app.domain.interfaces import PasswordHasher, UserRepository
from app.domain.models import (
    InvalidCredentials,
    User,
    UserAlreadyExists,
    ValidationError,
)

logger = logging.getLogger(__name__)


class AuthService:
    def __init__(self, users: UserRepository, hasher: PasswordHasher) -> None:
        self._users = users
        self._hasher = hasher

    def register(self, username: str, password: str) -> User:
        username = username.strip()
        if re.fullmatch(r"\w{3,64}", username) is None:
            raise ValidationError(
                "Имя: от 3 до 64 букв, цифр или знаков подчёркивания."
            )
        if not 8 <= len(password) <= 128:
            raise ValidationError("Пароль должен содержать от 8 до 128 символов.")
        if self._users.get_by_username(username) is not None:
            raise UserAlreadyExists("Это имя уже занято.")
        user = self._users.create(username, self._hasher.hash(password))
        logger.info("Registered user id=%s", user.id)
        return user

    def login(self, username: str, password: str) -> User:
        user = self._users.get_by_username(username.strip())
        if user is None or not self._hasher.verify(user.hashed_password, password):
            raise InvalidCredentials("Неверное имя пользователя или пароль.")
        logger.info("Logged in user id=%s", user.id)
        return user

    def get_user(self, user_id: int) -> User | None:
        return self._users.get_by_id(user_id)
