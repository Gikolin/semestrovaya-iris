import os
import re
import secrets

import httpx


def csrf_token(client: httpx.Client, path: str) -> str:
    response = client.get(path)
    response.raise_for_status()
    match = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', response.text)
    if match is None:
        raise RuntimeError(f"CSRF token not found: {path}")
    return match.group(1)


def main() -> None:
    api_url = os.environ.get("SMOKE_API_URL", "http://localhost:8000")
    web_url = os.environ.get("SMOKE_WEB_URL", "http://localhost:5000")
    with httpx.Client(base_url=api_url, timeout=15) as api:
        health = api.get("/health")
        health.raise_for_status()
        assert health.json()["ready"] is True
        info = api.get("/model-info")
        info.raise_for_status()
        assert info.json()["model_version"] == "1.0.0"
        assert info.json()["model_name"] == "Iris classifier"
        assert info.json()["feature_types"] == {
            "sepal_length": "float",
            "sepal_width": "float",
            "petal_length": "float",
            "petal_width": "float",
        }
    username = "smoke_" + secrets.token_hex(6)
    password = secrets.token_urlsafe(24)
    with httpx.Client(base_url=web_url, timeout=15, follow_redirects=True) as client:
        response = client.post(
            "/register",
            data={
                "csrf_token": csrf_token(client, "/register"),
                "username": username,
                "password": password,
            },
        )
        response.raise_for_status()
        assert response.url.path == "/login"
        response = client.post(
            "/login",
            data={
                "csrf_token": csrf_token(client, "/login"),
                "username": username,
                "password": password,
            },
        )
        response.raise_for_status()
        assert response.url.path == "/predict"
        response = client.post(
            "/predict",
            data={
                "csrf_token": csrf_token(client, "/predict"),
                "sepal_length": "5.1",
                "sepal_width": "3.5",
                "petal_length": "1.4",
                "petal_width": "0.2",
            },
        )
        response.raise_for_status()
        assert "setosa" in response.text
        history = client.get("/history")
        history.raise_for_status()
        assert "setosa" in history.text and "1.0.0" in history.text
        response = client.post(
            "/logout", data={"csrf_token": csrf_token(client, "/predict")}
        )
        response.raise_for_status()
        assert response.url.path == "/login"
        assert client.get("/history").url.path == "/login"
    print(
        "HTTP smoke check passed: health, model-info, register, login, "
        "predict, history, logout"
    )


if __name__ == "__main__":
    main()
