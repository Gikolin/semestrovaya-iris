import logging
from collections.abc import Callable
from datetime import timedelta
from functools import wraps
from typing import cast

from flask import Flask, flash, g, redirect, render_template, session, url_for
from flask.typing import ResponseReturnValue
from flask_wtf import CSRFProtect, FlaskForm
from flask_wtf.csrf import CSRFError
from wtforms import FloatField, PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, InputRequired, Length, Regexp

from app.domain.interfaces import MLApiClient
from app.domain.models import (
    InvalidCredentials,
    IrisFeatures,
    MLUnavailable,
    Prediction,
    RepositoryError,
    User,
    UserAlreadyExists,
    ValidationError,
)
from app.infrastructure.config import WebSettings, setup_logging
from app.infrastructure.db import (
    SQLAlchemyPredictionRepository,
    SQLAlchemyUserRepository,
    create_db_engine,
    create_session_factory,
)
from app.infrastructure.ml_client import HttpxMLApiClient
from app.infrastructure.security import WerkzeugPasswordHasher
from app.services.auth import AuthService
from app.services.prediction import PredictionService

logger = logging.getLogger(__name__)


class LoginForm(FlaskForm):
    username = StringField(
        "Имя пользователя",
        validators=[
            DataRequired(message="Введите имя пользователя."),
            Length(max=64, message="Имя не должно быть длиннее 64 символов."),
        ],
        filters=[lambda value: value.strip() if value else value],
    )
    password = PasswordField(
        "Пароль",
        validators=[
            DataRequired(message="Введите пароль."),
            Length(max=128, message="Пароль не должен быть длиннее 128 символов."),
        ],
    )
    submit = SubmitField("Войти")


class RegisterForm(LoginForm):
    username = StringField(
        "Имя пользователя",
        validators=[
            DataRequired(message="Введите имя пользователя."),
            Regexp(
                r"^\w{3,64}$",
                message="Используйте 3–64 буквы, цифры или подчёркивания.",
            ),
        ],
        filters=[lambda value: value.strip() if value else value],
    )
    password = PasswordField(
        "Пароль",
        validators=[Length(min=8, max=128, message="Пароль: от 8 до 128 символов.")],
    )
    submit = SubmitField("Зарегистрироваться")


class PredictForm(FlaskForm):
    sepal_length = FloatField(
        "Длина чашелистика, см",
        validators=[InputRequired(message="Введите число.")],
        invalid_value_message="Введите корректное число.",
    )
    sepal_width = FloatField(
        "Ширина чашелистика, см",
        validators=[InputRequired(message="Введите число.")],
        invalid_value_message="Введите корректное число.",
    )
    petal_length = FloatField(
        "Длина лепестка, см",
        validators=[InputRequired(message="Введите число.")],
        invalid_value_message="Введите корректное число.",
    )
    petal_width = FloatField(
        "Ширина лепестка, см",
        validators=[InputRequired(message="Введите число.")],
        invalid_value_message="Введите корректное число.",
    )
    submit = SubmitField("Определить вид")


class LogoutForm(FlaskForm):
    submit = SubmitField("Выйти")


def current_user() -> User | None:
    return cast(User | None, getattr(g, "user", None))


def login_required(
    view: Callable[[], ResponseReturnValue],
) -> Callable[[], ResponseReturnValue]:
    @wraps(view)
    def wrapped() -> ResponseReturnValue:
        if current_user() is None:
            flash("Войдите, чтобы продолжить.", "info")
            return redirect(url_for("login"))
        return view()

    return wrapped


def create_app(
    settings: WebSettings | None = None, ml_client: MLApiClient | None = None
) -> Flask:
    setup_logging()
    settings = settings or WebSettings.from_env()
    application = Flask(__name__)
    application.config.update(
        SECRET_KEY=settings.secret_key,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=settings.cookie_secure,
        PERMANENT_SESSION_LIFETIME=timedelta(hours=12),
        MAX_CONTENT_LENGTH=16 * 1024,
    )
    CSRFProtect(application)
    engine = create_db_engine(settings.database_url)
    application.extensions["db_engine"] = engine
    sessions = create_session_factory(engine)
    auth = AuthService(SQLAlchemyUserRepository(sessions), WerkzeugPasswordHasher())
    predictions = PredictionService(
        SQLAlchemyPredictionRepository(sessions),
        ml_client if ml_client is not None else HttpxMLApiClient(settings.ml_api_url),
    )

    @application.before_request
    def load_user() -> None:
        user_id = session.get("user_id")
        g.user = auth.get_user(user_id) if isinstance(user_id, int) else None
        if user_id is not None and current_user() is None:
            session.clear()

    @application.context_processor
    def shared_context() -> dict[str, object]:
        return {"current_user": current_user(), "logout_form": LogoutForm()}

    @application.errorhandler(CSRFError)
    def csrf_error(error: CSRFError) -> ResponseReturnValue:
        return render_template(
            "error.html",
            message="Срок действия формы истёк. Обновите страницу и повторите.",
        ), 400

    @application.errorhandler(RepositoryError)
    def storage_error(error: RepositoryError) -> ResponseReturnValue:
        logger.error("Database operation failed", exc_info=True)
        return render_template(
            "error.html",
            message="База данных временно недоступна. Повторите попытку позже.",
        ), 503

    @application.get("/")
    def index() -> ResponseReturnValue:
        return redirect(url_for("predict" if current_user() else "login"))

    @application.route("/register", methods=["GET", "POST"])
    def register() -> ResponseReturnValue:
        form = RegisterForm()
        if form.validate_on_submit():
            try:
                auth.register(form.username.data or "", form.password.data or "")
            except (UserAlreadyExists, ValidationError) as exc:
                flash(str(exc), "danger")
            else:
                flash("Регистрация завершена. Войдите в аккаунт.", "success")
                return redirect(url_for("login"))
        return render_template("register.html", form=form)

    @application.route("/login", methods=["GET", "POST"])
    def login() -> ResponseReturnValue:
        form = LoginForm()
        if form.validate_on_submit():
            try:
                user = auth.login(form.username.data or "", form.password.data or "")
            except InvalidCredentials as exc:
                flash(str(exc), "danger")
            else:
                session.clear()
                session["user_id"] = user.id
                session.permanent = True
                return redirect(url_for("predict"))
        return render_template("login.html", form=form)

    @application.post("/logout")
    @login_required
    def logout() -> ResponseReturnValue:
        user = current_user()
        session.clear()
        logger.info("Logged out user id=%s", user.id if user else None)
        flash("Вы вышли из аккаунта.", "info")
        return redirect(url_for("login"))

    @application.route("/predict", methods=["GET", "POST"])
    @login_required
    def predict() -> ResponseReturnValue:
        form = PredictForm()
        prediction: Prediction | None = None
        status = 200
        if form.validate_on_submit():
            user = current_user()
            assert user is not None
            try:
                features = IrisFeatures(
                    cast(float, form.sepal_length.data),
                    cast(float, form.sepal_width.data),
                    cast(float, form.petal_length.data),
                    cast(float, form.petal_width.data),
                )
                prediction = predictions.predict_and_save(user.id, features)
            except ValidationError as exc:
                flash(str(exc), "danger")
                status = 400
            except MLUnavailable as exc:
                logger.error("Prediction unavailable for user id=%s", user.id)
                flash(str(exc), "danger")
                status = 503
        return render_template("predict.html", form=form, prediction=prediction), status

    @application.get("/history")
    @login_required
    def history() -> ResponseReturnValue:
        user = current_user()
        assert user is not None
        return render_template(
            "history.html", predictions=predictions.get_history(user.id)
        )

    logger.info("Web application initialized")
    return application
