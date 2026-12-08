import pytest
from fastapi.testclient import TestClient

from app import main
from app.auth import require_api_key


@pytest.fixture(autouse=True)
def clear_auth_override():
    main.app.dependency_overrides.pop(require_api_key, None)
    yield
    main.app.dependency_overrides.pop(require_api_key, None)


def test_private_api_rejects_missing_and_invalid_keys(monkeypatch):
    monkeypatch.setenv("ARTHUR_API_KEY", "a" * 48)
    client = TestClient(main.app)

    assert client.get("/approvals").status_code == 401
    assert client.get(
        "/approvals", headers={"X-API-Key": "wrong-key"}
    ).status_code == 401


def test_private_api_accepts_correct_key(monkeypatch):
    key = "b" * 48
    monkeypatch.setenv("ARTHUR_API_KEY", key)
    # Entering TestClient as a context manager runs the app lifespan, which
    # initializes the SQLite tables exactly as production startup does.
    with TestClient(main.app) as client:
        response = client.get("/approvals", headers={"X-API-Key": key})
    assert response.status_code == 200


def test_private_api_fails_closed_when_key_is_not_configured(monkeypatch):
    monkeypatch.delenv("ARTHUR_API_KEY", raising=False)
    client = TestClient(main.app)

    response = client.get("/approvals", headers={"X-API-Key": "c" * 48})
    assert response.status_code == 503


def test_health_and_swagger_remain_public(monkeypatch):
    monkeypatch.delenv("ARTHUR_API_KEY", raising=False)
    client = TestClient(main.app)

    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_openapi_declares_api_key_security_scheme():
    schema = main.app.openapi()
    assert "APIKeyHeader" in schema["components"]["securitySchemes"]
    assert {"APIKeyHeader": []} in schema["paths"]["/approvals"]["get"]["security"]
