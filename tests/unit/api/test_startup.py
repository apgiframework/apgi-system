"""The API has to start, and its first requests have to reach real code.

Most API tests build the app without its lifespan, so nothing else runs start-up.
"""

import json
import os
import subprocess
import sys
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.main as main
from api.config import Settings
from api.database import connection
from api.middleware.rate_limiting import RateLimitingMiddleware
from api.middleware.schema_validation import ResponseSchemaValidationMiddleware
from api.services import session_manager
from api.services.data_export import DataExportService


@pytest.fixture
def started(monkeypatch):
    """A client of the real app after its real start-up, with the two servers it needs faked."""
    client = MagicMock(ping=AsyncMock(return_value=True), close=AsyncMock())
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "close_db", lambda: None)
    monkeypatch.setattr(main.redis, "from_url", lambda *args, **kwargs: client)
    monkeypatch.setattr("api.middleware.rate_limiting._global_rate_limiter", None)
    for name in ("_session_manager", "_redis_client"):
        monkeypatch.setattr(session_manager, name, None)
    with TestClient(main.create_app()) as test_client:
        yield test_client


def test_start_up_completes_and_initialises_the_session_manager(started):
    manager = session_manager.get_session_manager()
    # Not sqlalchemy.orm.Session itself, which is bound to no database
    assert manager.db_session_factory is connection.SessionLocal


def test_probes_answer_over_plain_http_without_a_token(started, monkeypatch):
    service = MagicMock()
    service.check_readiness = AsyncMock(return_value={"database": "healthy", "redis": "unhealthy"})
    service.perform_health_check = AsyncMock(
        return_value={"status": "healthy", "checks": {"database": {"message": "db at 10.0.0.1"}}}
    )
    monkeypatch.setattr("api.routes.health.health_service", service)

    assert started.get("/v1/health/live", follow_redirects=False).status_code == 200
    public = started.get("/v1/health", follow_redirects=False)
    assert (public.status_code, public.json()) == (200, {"status": "healthy"})
    ready = started.get("/v1/health/ready", follow_redirects=False)
    assert ready.status_code == 503
    assert ready.json()["components"] == {"database": "healthy", "redis": "unhealthy"}


@pytest.mark.parametrize(
    "extra, expected",
    [({}, "HS256"), ({"JWT_PRIVATE_KEY": "a", "JWT_PUBLIC_KEY": "b"}, "RS256")],
)
def test_signing_algorithm_follows_the_configured_keys(monkeypatch, extra, expected):
    for name in ("JWT_ALGORITHM", "JWT_PRIVATE_KEY", "JWT_PUBLIC_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in extra.items():
        monkeypatch.setenv(name, value)
    assert Settings().jwt_algorithm == expected


def test_rs256_without_a_key_pair_is_refused_at_start_up(monkeypatch):
    monkeypatch.setenv("JWT_ALGORITHM", "RS256")
    monkeypatch.delenv("JWT_PRIVATE_KEY", raising=False)
    with pytest.raises(ValueError, match="JWT_PRIVATE_KEY"):
        Settings()


def _limited_app():
    app = FastAPI()
    app.add_middleware(RateLimitingMiddleware)
    calls = []

    @app.post("/v1/sessions")
    def create():
        calls.append(1)
        raise RuntimeError("application error")

    return TestClient(app, raise_server_exceptions=False), calls


def test_a_failing_request_is_not_repeated_by_the_rate_limiter(monkeypatch):
    monkeypatch.setattr("api.middleware.rate_limiting._global_rate_limiter", None)
    client, calls = _limited_app()
    assert client.post("/v1/sessions").status_code == 500
    assert calls == [1]


@pytest.mark.parametrize(
    "method, path, expected",
    [
        ("POST", "/v1/sessions", "session:create"),
        ("POST", "/v1/sessions/x/pause", "session:control"),
        ("POST", "/v1/sessions/x/tasks", "task:execute"),
        ("GET", "/v1/sessions/x/export", "data:export"),
        ("GET", "/v1/sessions/x", "session:read"),
        ("DELETE", "/v1/sessions/x", "session:delete"),
    ],
)
def test_rate_limit_class_of_each_session_route(method, path, expected):
    request = MagicMock(method=method)
    request.url.path = path
    assert RateLimitingMiddleware(FastAPI())._get_endpoint_identifier(request) == expected


async def test_export_handles_the_bounded_history_of_a_live_system():
    history = {"time": deque([0.0, 10.0, 20.0]), "free_energy": deque([1.0, 2.0, 3.0])}
    session = MagicMock(get_state=AsyncMock(return_value={"history": history}))
    service = DataExportService(MagicMock(get_session=AsyncMock(return_value=session)))

    body, _ = await service.export_session_data("s", format="json", start_time=10.0)
    assert json.loads(body)["history"] == {"time": [10.0, 20.0], "free_energy": [2.0, 3.0]}
    late, _ = await service.export_session_data("s", format="json", start_time=99.0)
    assert json.loads(late)["history"]["time"] == []
    series = await service.export_time_series("s", ["free_energy"], downsample=2)
    assert series["data"]["free_energy"] == [1.0, 3.0]


def test_schema_validation_reads_the_body_and_still_returns_it(monkeypatch):
    app = FastAPI()
    app.add_middleware(ResponseSchemaValidationMiddleware, enabled=True)
    failures = []
    monkeypatch.setattr(
        ResponseSchemaValidationMiddleware,
        "_log_validation_failure",
        lambda self, **kwargs: failures.append(kwargs["error"]),
    )

    @app.get("/thing")
    def thing() -> dict:
        return {"a": 1}

    assert TestClient(app).get("/thing").json() == {"a": 1}
    assert failures == []


def test_the_module_imports_with_only_the_shared_secret_set():
    env = {k: v for k, v in os.environ.items() if not k.startswith("JWT_")}
    env.update(ENVIRONMENT="development", JWT_SECRET_KEY="Test-only-0123456789-abcdefghij-XYZ")
    code = "from api.config import settings; print(settings.jwt_algorithm)"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.split()[-1] == "HS256", done.stderr[-500:]
