# Классификатор ирисов

Веб-приложение определяет вид ириса по четырём размерам цветка. Пользователь
регистрируется, входит в аккаунт, отправляет измерения и просматривает личную
историю. Возможные виды: `setosa`, `versicolor`, `virginica`.

## Устройство

```text
Браузер → Flask :5000 → HTTP /predict → FastAPI :8000 → модель
             ↓
        PostgreSQL :5432
```

Код разделён на четыре слоя:

- `domain`: неизменяемые dataclasses, ошибки и контракты `Protocol`.
- `services`: регистрация, вход, предсказание с сохранением, история и инференс.
  Зависит только от предметной области и стандартной библиотеки.
- `infrastructure`: SQLAlchemy-репозитории, Werkzeug-хешер, HTTP-клиент и модель.
- `api` и `web`: обработчики HTTP, валидация, формы и явная сборка зависимостей.

Flask получает предсказания через `httpx`. FastAPI загружает модель при старте;
если файла нет, обучает `StandardScaler + RandomForestClassifier` на встроенных
150 примерах Iris и сохраняет `iris_model.joblib`. Интернет для обучения не нужен.
Файл модели хранится в доверенном каталоге: не подменяйте его сторонними файлами.
Уверенность — оценка вероятности класса моделью, а не гарантия правильного ответа.

Пользователи и предсказания хранятся в PostgreSQL. Пароли хешируются с помощью
Werkzeug, формы защищены Flask-WTF CSRF, авторизация использует подписанную сессию.
История выбирается только для текущего пользователя. Alembic управляет схемой БД.

## Стек

Python 3.12+, uv, FastAPI, Uvicorn, Flask, Gunicorn, Bootstrap 5,
SQLAlchemy 2, Alembic, PostgreSQL 16, scikit-learn, httpx, pytest, Ruff и mypy.
Зависимости зафиксированы в `uv.lock`.

## Запуск в Docker

Нужны Docker Engine и Docker Compose v2 или новее.

```sh
docker compose up -d --build
```

Откройте <http://localhost:5000>. Документация API: <http://localhost:8000/docs>.
При старте веб-контейнер применяет миграции, затем запускает Gunicorn. БД и API
должны пройти healthcheck до запуска Flask. Данные и модель сохраняются в volumes.
Создавать `.env` для локального демонстрационного запуска не требуется.

```sh
docker compose logs -f
docker compose down
```

Команда `docker compose down -v` также удаляет БД и сохранённую модель.

## Настройки

Для своих настроек скопируйте `.env.example` в `.env`. Python читает настройки из
окружения с загрузкой `.env`; Compose передаёт значения контейнерам отдельно.

| Переменная | Назначение |
| --- | --- |
| `POSTGRES_DB` | Имя БД в Compose, по умолчанию `iris` |
| `POSTGRES_USER` | Пользователь БД в Compose, по умолчанию `iris` |
| `POSTGRES_PASSWORD` | Пароль БД; демонстрационное значение задано в Compose |
| `POSTGRES_PORT` | Внешний порт БД, по умолчанию `15432`; внутри Docker — `5432` |
| `DATABASE_URL` | SQLAlchemy URL для локальных миграций и Flask |
| `SECRET_KEY` | Ключ подписи сессий Flask и CSRF |
| `ML_API_URL` | Адрес FastAPI для локального запуска Flask |
| `MODEL_DIR` | Каталог модели для локального FastAPI |
| `SESSION_COOKIE_SECURE` | `true` для передачи cookie только по HTTPS |

В Compose `DATABASE_URL` строится из `POSTGRES_*`, `ML_API_URL` указывает на
`http://fastapi:8000`, а `MODEL_DIR` — на `/app/models`.
Перед размещением в сети замените демонстрационные пароль и ключ сессий,
настройте HTTPS и `SESSION_COOKIE_SECURE=true`. Спецсимволы в пароле БД следует
кодировать для использования в URL. Опубликованные порты привязаны к localhost.

## Локальный запуск

Установите uv и Python 3.12 или новее. Из корня проекта:

```sh
uv sync --frozen
```

Скопируйте `.env.example` в `.env`. Запустите PostgreSQL через
`docker compose up -d db`, затем выполните:

```sh
uv run alembic upgrade head
uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

В другом терминале:

```sh
uv run flask --app app.web.app:create_app run --host 127.0.0.1 --port 5000
```

Для локальной работы без PostgreSQL можно задать в `.env`
`DATABASE_URL=sqlite:///iris.db` и применить ту же миграцию.

## Интерфейс и API

- `/register`: создание аккаунта; имя длиной 3–64 символа, пароль 8–128 символов.
- `/login`: вход в аккаунт.
- `/predict`: четыре положительных конечных размера в сантиметрах и результат
  с видом, уверенностью и версией модели.
- `/history`: личная история от новых записей к старым, даты в UTC.
- `POST /logout`: выход из аккаунта с CSRF-проверкой.

FastAPI предоставляет `GET /health` (200 при готовой модели, иначе 503),
`GET /model-info` и `POST /predict`. Неверные измерения возвращают 422.

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Ответ содержит `predicted_class`, `confidence` от 0 до 1 и `model_version`.

## Проверки

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

Тесты сервисов используют реализации в памяти. Интеграционные тесты проверяют
API, реальное обучение и повторную загрузку модели, миграции, SQLite-репозитории,
хеширование, CSRF, изоляцию истории и обработку недоступности HTTP-сервиса.
Отдельная проверка контролирует зависимости внутренних слоёв.

Для включения проверок перед коммитом:

```sh
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

После запуска обоих сервисов полный сценарий по HTTP проверяется командой:

```sh
uv run python tools/smoke.py
```

Она создаёт тестовый аккаунт и предсказание в рабочей БД. Адреса можно изменить
через `SMOKE_API_URL` и `SMOKE_WEB_URL`.
